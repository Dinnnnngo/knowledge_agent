# 先从 Store 重开文件理解会话，再看审批的跨进程恢复与并发竞争。所有写入使用本用例的临时路径。
"""仅使用临时 SQLite 文件和固定虚构订单。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.procurement.orders import lookup
from src.state import approval
from src.state.store import Store


class Persistence(unittest.TestCase):
    # 把尚不存在的子目录也放进路径，初始化必须能创建需要的目录。
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "演示" / "test.sqlite"

    # 写十轮后重新构造 Store。最近八轮、累计轮数、首题标题是三种不同的读取口径。
    def test_restart_history(self):
        store = Store(self.path)
        store.append("other", {"question": "另一个会话"})
        for n in range(10):
            store.append("main", {"question": str(n), "answer": "答", "order_id": "PO-1001",
                                  "trace": [{"step": n}]})
        reopened = Store(self.path)
        history = reopened.history("main")
        self.assertEqual([row["question"] for row in history], list("23456789"))
        self.assertEqual(history[-1]["trace"], [{"step": 9}])
        self.assertEqual(reopened.history("other"), [{"question": "另一个会话"}])
        self.assertEqual(reopened.history("new"), [])
        self.assertEqual(reopened.sessions()[0]["turn_count"], 10)
        self.assertEqual(reopened.sessions()[0]["title"], "0")
        with self.assertRaises(ValueError):
            reopened.append("", {})

    # 先发起挂起的申请，再让新解释器决定。最终同时核对审批记录、订单状态和重复提交行为。
    def test_approval_in_new_process(self):
        row = approval.start(self.path, "A", "po-1001")
        self.assertEqual(row["status"], "pending")
        self.assertEqual(row["approver"], "财务主管")
        self.assertIn("满10000", row["evidence"])
        self.assertEqual(Store(self.path).sessions()[0]["title"], "PO-1001")
        # 真正跨进程恢复，不能依赖当前解释器中的对象或全局变量。
        code = """import sys, json
from pathlib import Path
from src.state.approval import decide
print(json.dumps(decide(Path(sys.argv[1]), 'A', sys.argv[2], True)))
"""
        # 通过解释器的 -c 运行上面的独立程序，输出用 JSON 传回，避免意外复用父进程内存。
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code,
                               str(self.path), row["request_id"]],
                              check=True, capture_output=True, timeout=45)
        final = json.loads(proc.stdout)
        self.assertEqual(final["status"], "approved")
        self.assertTrue(final["decided_at"])
        self.assertEqual(approval.list_requests(self.path, "A"), [final])
        self.assertEqual(lookup(self.path, "PO-1001")["status"], "已通过")
        self.assertEqual(approval.start(self.path, "A", "PO-1001"), final)
        with self.assertRaises(ValueError):
            approval.decide(self.path, "A", row["request_id"], False)

    # 模拟没有 SqliteSaver 的路径，验证错误会话不能处理别人的申请，并检查合法拒绝后的终态。
    def test_decline_and_thread_isolation(self):
        with patch.object(approval, "SqliteSaver", None):
            row = approval.start(self.path, "A", "PO-1001")
            self.assertEqual(approval.list_requests(self.path, "B"), [])
            with self.assertRaises(ValueError):
                approval.start(self.path, "B", "PO-1001")
            with self.assertRaises(ValueError):
                approval.decide(self.path, "B", row["request_id"], True)
            with self.assertRaises(ValueError):
                approval.decide(self.path, "A", row["request_id"], "false")
            final = approval.decide(self.path, "A", row["request_id"], False)
            self.assertEqual(final["status"], "rejected")

    # 排除不具备申请条件的订单，再修改已申请订单，验证决定前会复核原始数据。
    def test_completed_unknown_and_changed(self):
        for order_id in ["PO-1002", "PO-9999", "PO-1"]:
            with self.assertRaises(ValueError):
                approval.start(self.path, "A", order_id)
        self.assertEqual(approval.list_requests(self.path, "A"), [])
        row = approval.start(self.path, "A", "PO-1001")
        with Store(self.path).connection() as db:
            db.execute("UPDATE purchase_orders SET amount_yuan=5 WHERE order_id='PO-1001'")
        with self.assertRaisesRegex(ValueError, "变更"):
            approval.decide(self.path, "A", row["request_id"], True)
        self.assertEqual(approval.list_requests(self.path, "A"), [row])

    # 并发发起应得到同一请求号，并发作出相反决定则只能有一方生效，具体谁先获得写入机会不固定。
    def test_simultaneous_submit(self):
        # 线程池为每次调用传一个占位值，两个调用使用相同业务输入，只比较返回的请求号。
        def submit(_):
            return approval.start(self.path, "A", "PO-1001")["request_id"]

        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(submit, range(2))
            self.assertEqual(first, second)

            # 把同一申请的不同决定转换为状态或冲突标记，让主线程统一断言。
            def confirm(agree):
                try:
                    return approval.decide(self.path, "A", first, agree)["status"]
                except ValueError:
                    return "conflict"

            results = list(pool.map(confirm, (True, False)))
        self.assertEqual(results.count("conflict"), 1)
        self.assertIn(approval.list_requests(self.path, "A")[0]["status"], results)


if __name__ == "__main__":
    unittest.main()

