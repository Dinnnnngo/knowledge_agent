# 从 state.approval 的申请、决定、重置读到 MCP 回查，再看写入失败时的事务回滚和旧表迁移。
# 这些用例同时检查业务表与审计记录，LangGraph 检查点另行保存，不能只用一条成功提示判断恢复是否正确。
"""模拟订单闭环。所有重置、并发和回滚实验只使用临时数据库。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.procurement.client import query_order, use_procurement
from src.procurement.orders import lookup
from src.state import approval
from src.state.store import REQUEST_SCHEMA, Store


class OrderClosure(TestCase):
    # 每个用例持有独立临时目录，数据库路径和基准单号放在测试实例上，线程和子进程通过同一路径访问该样本。
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "fictional.sqlite"
        self.key = "PO-1001"

    # 同一订单先通过、重置再驳回。用实际 MCP 客户端回查状态，并按不同会话检查旧申请与新决定能否分别找回。
    def test_audit_replay_and_mcp(self):
        first = approval.start(self.path, "A", self.key)
        result = approval.decide(self.path, "A", first["request_id"], True, "  李一 ")
        self.assertEqual(result["actor"], "李一")
        with use_procurement(self.path):
            self.assertEqual(query_order(self.key)["status"], "已通过")
            restored = approval.reset_demo(self.path, "A", self.key, True, "演示员")
            self.assertEqual(restored, query_order(self.key))
            self.assertEqual(restored["status"], "待审批")
            next_row = approval.start(self.path, "B", self.key)
            # 重置后的申请应使用新编号。旧编号仍能定位历史，但不能再提交决定。
            self.assertNotEqual(first["request_id"], next_row["request_id"])
            with self.assertRaisesRegex(ValueError, "重复"):
                approval.decide(self.path, "A", first["request_id"], False)
            approval.decide(self.path, "B", next_row["request_id"], False, "赵二")
            self.assertEqual(query_order(self.key)["status"], "已驳回")
        self.assertEqual(approval.list_requests(self.path, "A"), [result])
        self.assertEqual(approval.list_requests(self.path, "B")[0]["actor"], "赵二")
        # 按单号读取的审计跨会话且按新到旧排列。逐项核对操作者、业务时间及状态变化，避免只检查事件总数。
        events = approval.audit(self.path, self.key)
        self.assertEqual([r["action"] for r in events], ["rejected", "submitted", "reset", "approved", "submitted"])
        self.assertEqual(events[3]["created_at"], result["decided_at"])
        self.assertEqual(events[3]["actor"], "李一")
        self.assertEqual(events[2]["actor"], "演示员")
        self.assertEqual((events[0]["before_status"], events[0]["after_status"]), ("待审批", "已驳回"))

    # 先拒绝待批重置、非法姓名与模糊确认，再让两个任务竞争同一次重置，检查只有一份成功记录。
    def test_guard_and_concurrent_reset(self):
        first = approval.start(self.path, "A", self.key)
        with self.assertRaisesRegex(ValueError, "先处理"):
            approval.reset_demo(self.path, "B", self.key, True)
        for actor in ["", "  ", "姓名\n", "x"*41, 1]:
            with self.assertRaises(ValueError):
                approval.decide(self.path, "A", first["request_id"], True, actor)
        approval.decide(self.path, "A", first["request_id"], True)
        for confirm in [False, "true", 1, None]:
            with self.assertRaises(ValueError):
                approval.reset_demo(self.path, "A", self.key, confirm)
        for key in ["PO-1002", "PO-1003", "PO-2000", "PO-1", None]:
            with self.assertRaises(ValueError):
                approval.reset_demo(self.path, "A", key, True)
        self.assertEqual(lookup(self.path, self.key)["status"], "已通过")

        # 线程池按迭代项传参，下划线表示忽略任务序号。每个任务针对同一订单，业务冲突转成可比较的结果。
        def reset(_):
            try:
                return approval.reset_demo(self.path, "A", self.key, True)["status"]
            except ValueError:
                return "conflict"

        with ThreadPoolExecutor(2) as pool:
            # assertCountEqual 比较元素及次数，不依赖哪个线程先得到写锁。数据库异常仍会通过迭代结果暴露。
            self.assertCountEqual(pool.map(reset, range(2)), ["待审批", "conflict"])
        self.assertEqual(len(approval.audit(self.path, self.key)), 3)
        self.assertEqual(lookup(self.path, "PO-1002")["status"], "已完成")

    # 在写审计时注入 SQLite 异常，确认申请、订单和日志共同回滚，然后用相反决定重试同一申请。
    def test_decision_rollback_and_retry(self):
        row = approval.start(self.path, "A", self.key)
        with patch.object(approval, "_record", side_effect=sqlite3.OperationalError("模拟日志写入失败")):
            with self.assertRaises(sqlite3.OperationalError):
                approval.decide(self.path, "A", row["request_id"], True)
        self.assertEqual(approval.list_requests(self.path, "A"), [row])
        self.assertEqual(lookup(self.path, self.key)["status"], "待审批")
        self.assertEqual(len(approval.audit(self.path, self.key)), 1)
        # 离开 patch 后恢复实际写入。图可能已走到终点，这次驳回能检验业务仍待批时能否重新进入等待点。
        approval.decide(self.path, "A", row["request_id"], False)
        self.assertEqual(lookup(self.path, self.key)["status"], "已驳回")

    # 构造旧版唯一约束和另一笔待批申请，验证重置失败后能重试迁移，旧历史及未完成审批仍可使用。
    def test_legacy_reset_keeps_old_history_and_pending_checkpoint(self):
        # 旧表按单号永久唯一，已决定记录未回写原单，也没有审批人姓名。
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(REQUEST_SCHEMA.replace("order_id TEXT NOT NULL,", "order_id TEXT NOT NULL UNIQUE,"))
            db.execute("""INSERT INTO approval_requests VALUES
                         ('legacy','A','PO-1001',12800,'财务主管','样例','样例','approved','old','old')""")
        pending = approval.start(self.path, "A", "PO-1003")
        self.assertEqual(lookup(self.path, self.key)["status"], "待审批")
        self.assertFalse(approval.audit(self.path, self.key))
        with patch.object(approval, "_record", side_effect=sqlite3.OperationalError("模拟重置失败")):
            with self.assertRaises(sqlite3.OperationalError):
                approval.reset_demo(self.path, "A", self.key, True)
        # 通过 sqlite_master 核对失败事务没有留下改名后的表。成功重试后再查备份表行数，检查两条旧记录都保留。
        with Store(self.path).connection() as db:
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='approval_requests_before_replay'").fetchone())
        approval.reset_demo(self.path, "A", self.key, True)
        with Store(self.path).connection() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM approval_requests_before_replay").fetchone()[0], 2)
        approval.start(self.path, "A", self.key)
        # 使用迁移前保存的申请编号继续审批另一笔订单，验证重置一笔订单不会让其他待处理申请失效。
        approval.decide(self.path, "A", pending["request_id"], True)
        history = {r["request_id"]: r for r in approval.list_requests(self.path, "A")}
        self.assertEqual(len(history), 3)
        self.assertEqual(history["legacy"]["actor"], "历史未记录")
        self.assertEqual(lookup(self.path, "PO-1003")["status"], "已通过")
