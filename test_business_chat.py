# 业务聊天的回归入口。先读 setUp 如何绑定采购库，再沿 respond → query_order → MCP 看订单事实和假设金额如何分开。
# 用例直接调用 service.business_chat，不经过网页。局部 patch 的用例专门隔离查单依赖。
"""独立业务对话验收，仅使用虚构的临时订单库。"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.procurement.client import use_procurement
from src.procurement.orders import initialize, lookup
from src.service.business_chat import respond
from src.state.approval import policy_for


class BusinessChatTests(unittest.TestCase):
    # 每个用例创建独立库并进入查单上下文。enterContext 让 unittest 在用例结束时先还原路径，再清理临时目录。
    def setUp(self):
        self.db = Path(self.enterContext(TemporaryDirectory())) / "fake.db"
        initialize(self.db)
        self.enterContext(use_procurement(self.db))

    # 连续查单、问依据、试算、回到实际值。对比事件、回答、下一轮记忆和库中原单，验证试算没有写回订单。
    def test_mcp_actual_scenario_and_back(self):
        memory = {}
        before = lookup(self.db, "PO-1001")
        for prompt, amount in [("PO-1001金额和状态", None), ("为什么这笔订单需要财务主管审批？", 12800),
                               ("如果降低到9000元呢？", 9000), ("那实际金额呢？", None)]:
            events = []
            # 传入列表的 append 方法作为回调，每次事件都按执行顺序留下记录。第一个结果要与直接查库一致。
            result = respond(prompt, memory, on_event=events.append)
            self.assertEqual(result["reason"], "final", result)
            self.assertEqual(result["order_id"], "PO-1001")
            self.assertIn("12800", result["answer"])
            self.assertIn("待审批", result["answer"])
            self.assertEqual(events[0]["name"], "lookup_purchase_order")
            self.assertEqual(events[0]["result"], before)
            # JSON 往返模拟一轮记忆保存再读取，避免测试依赖旧字典的对象身份。这里没有调用会话存储层。
            memory = json.loads(json.dumps(result["memory"]))
            if amount is not None:
                rule = policy_for(amount)
                self.assertEqual(events[1]["name"], "search_policy")
                self.assertEqual(events[1]["args"]["amount_yuan"], amount)
                self.assertEqual(events[1]["result"]["passages"], [
                    {"source": rule["source"], "text": rule["evidence"]}])
                self.assertIn(rule["approver"], result["answer"])
                self.assertIn(rule["evidence"], result["answer"])
                if amount == 9000:
                    self.assertIn("未修改", result["answer"])
                    self.assertEqual(memory["hypothetical_yuan"], amount)
            else:
                self.assertEqual(len(events), 1)
                self.assertNotIn("9000", result["answer"])
                self.assertNotIn("hypothetical_yuan", memory)
        self.assertEqual(lookup(self.db, "PO-1001"), before)

    # 在两轮之间直接变更样本订单，断言追问会按新金额重新匹配制度。随后用显式新单号覆盖旧记忆与手动选择。
    def test_live_refresh_and_replacement(self):
        reply = respond("谁审批？", {}, "PO-1001")
        self.assertIn("财务主管", reply["answer"])
        # 右侧的 db 事务先提交，外层 closing 再关闭连接。后续 MCP 进程才能看到提交的测试数据。
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE purchase_orders SET status='已完成', amount_yuan=3800 WHERE order_id='PO-1001'")
        refreshed = respond("现在谁来审批？", reply["memory"])
        self.assertIn("已完成", refreshed["answer"])
        self.assertIn("部门经理", refreshed["answer"])
        replaced = respond("那 po-1003 呢？", refreshed["memory"], "PO-1001")
        self.assertEqual(replaced["order_id"], "PO-1003")
        self.assertIn("6200", replaced["answer"])
        self.assertIn("待审批", respond("状态呢？", replaced["memory"])["answer"])

    # 给出未知、残缺或多个编号后再追问，验证旧订单不会被自动带回。subTest 让失败报告指出具体输入。
    def test_invalid_selection_forgets_old_order(self):
        for prompt in ["PO-9999", "PO-01", "PO-1002x", "PO-1002 和 PO-1001", "订单1002", "1002", "那1002呢？"]:
            with self.subTest(prompt=prompt):
                result = respond(prompt, {"order_id": "PO-1001"}, "PO-1001")
                self.assertEqual(result["reason"], "guard")
                self.assertIsNone(result["order_id"])
                if prompt == "PO-9999":
                    self.assertIn("未找到", result["answer"])
                followup = respond("状态呢？", result["memory"], "PO-1001")
                self.assertEqual(followup["reason"], "guard")
                self.assertNotIn("12800", followup["answer"])

    # patch 替换业务模块实际引用的函数并注入 query。除了提示文案，还要验证越界请求根本没触发查单。
    @patch("src.service.business_chat.query_order")
    def test_guard_does_not_guess_or_execute(self, query):
        self.assertIn("单号", respond("金额多少？", {})["answer"])
        self.assertIn("我能", respond("你好", {})["answer"])
        for prompt in ["审批 PO-1001", "请帮我提交审批", "PO-1001供应商是谁？", "请总结上传的文件", "年假几天",
                       "库存多少", "如果降低9000元", "若为1000元到12000元", "如果金额为-800元", "如果改为1.5元"]:
            with self.subTest(prompt=prompt):
                result = respond(prompt, {"order_id": "PO-1001"})
                self.assertEqual(result["reason"], "guard")
                self.assertTrue(result["answer"])
                self.assertIsNone(result["order_id"])
        query.assert_not_called()

    # 用临时库直查代替子进程，单独验证一万元边界、假设追问和换单后清除假设。
    def test_boundary_and_scenario_followup(self):
        with patch("src.service.business_chat.query_order", side_effect=lambda key: lookup(self.db, key)):
            result = respond("如果一万元呢", {}, "PO-1002")
            self.assertIn("财务主管", result["answer"])
            result = respond("为什么？", result["memory"])
            self.assertIn("假设", result["answer"])
            self.assertIn("财务主管", result["answer"])
            result = respond("那八千呢", result["memory"])
            self.assertIn("部门经理", result["answer"])
            result = respond("那PO-1001呢？", result["memory"])
            self.assertIn("财务主管", result["answer"])
            self.assertNotIn("假设", result["answer"])

    # 用固定超时结果替代 MCP，验证已有记忆只能提供待查单号，不能充当本次查单事实。
    @patch("src.service.business_chat.query_order", return_value={"error": "tool_timeout", "message": "采购服务超时"})
    def test_unavailable_never_uses_prior_facts(self, query):
        events = []
        result = respond("谁批准？", {"order_id": "PO-1001", "hypothetical_yuan": 9000}, on_event=events.append)
        query.assert_called_once_with("PO-1001")
        self.assertEqual(result["reason"], "guard")
        self.assertIsNone(result["order_id"])
        self.assertEqual(result["answer"], "采购服务超时")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["result"]["error"], "tool_timeout")


if __name__ == "__main__":
    unittest.main()
