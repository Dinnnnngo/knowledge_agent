# 旧版 app.py 面板回归。先看消息替身和 ask 的上下文，再看页面重跑。V3 六模块入口的验证见 test_v3_ui.py。
"""隔离的网页与会话测试。模型消息由脚本给出，Chroma 使用临时内存集合。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.agent import panel
from src.agent.conversation import ask
from src.rag import library
from src.rag.embeddings import get_embeddings


# 用单号构造请求工具的 AIMessage。正文为空时，tool_calls 仍可携带有效动作。
def order(key):
    return AIMessage(content="", tool_calls=[
        {"name": "lookup_purchase_order", "args": {"order_id": key}, "id": "o"}
    ])


# 按传入顺序返回消息，模拟 bind_tools 之后的多轮调用，跳过真实推理。
def model(*messages):
    fake = Mock()
    fake.bind_tools.return_value.invoke.side_effect = messages
    return fake


class ConversationTest(unittest.TestCase):
    # 编号缺失、歧义或不合规时应要求补充信息，不能让模型代猜。
    def test_missing_ambiguous_and_malformed(self):
        with patch("src.agent.conversation.run_agent") as run:
            for prompt, previous in [("这笔订单谁审批？", None), ("PO-1 谁审批？", "PO-1001"),
                                     ("这笔单子1002的状态？", "PO-1001"), ("这笔 1002", "PO-1001"),
                                     ("这笔单号：１００２", "PO-1001"), ("PO–1002", "PO-1001"),
                                     ("订单 1002", "PO-1001"), ("PO-1001 和 PO-1002", "PO-1001")]:
                turn = ask(prompt, previous)
                self.assertIsNone(turn.order_id)
                self.assertIn("单号", turn.answer)
            run.assert_not_called()

    # 新单号应取代旧单号，未知单号应清除关联，避免追问误查旧单。
    def test_replace_and_forget(self):
        ok = AIMessage(content="已完成")
        turn = ask("查 po-1002", "PO-1001", model=model(order("PO-1002"), ok))
        self.assertEqual(turn.order_id, "PO-1002")
        unknown = ask("PO-9999", turn.order_id, model=model(order("PO-9999"), ok))
        self.assertIn("未找到", unknown.answer)
        self.assertIsNone(unknown.order_id)
        self.assertIn("提供单号", ask("状态呢", unknown.order_id).answer)

    # 故意让模型给出没有工具证据的结论，检查上层回复有没有拦住它。
    def test_missing_evidence(self):
        response = AIMessage(content="虚构结论")
        turn = ask("谁审批？", "PO-1001", model=model(order("PO-1001"), response, response))
        self.assertIn("未取得制度依据", turn.answer)
        self.assertNotIn("虚构", ask("查 PO-1001", None, model=model(response)).answer)

    # 区分无效单号与查制度超时。后者的单号已经核实，可以留给后续追问。
    def test_failed_tool_blocks_fabrication(self):
        invented = AIMessage(content="已完成")
        unconfirmed = ask("查采购单", None, model=model(order("PO-1001"), invented))
        self.assertIn("有效单号", unconfirmed.answer)
        self.assertIsNone(unconfirmed.order_id)
        policy = AIMessage(content="", tool_calls=[
            {"name": "search_policy", "args": {"query": "星湾采购审批"}, "id": "s"}
        ])
        turn = ask("PO-1001 应该找哪个岗位批准？", None, model=model(order("PO-1001"), policy, invented),
                   policy_search=Mock(side_effect=TimeoutError))
        self.assertIn("超时", turn.answer)
        self.assertEqual(turn.order_id, "PO-1001")

    # 用确定性向量替身测试制度库缓存复用，禁止进入个人文档检索。
    def test_cached_policy(self):
        options = get_embeddings().client_kwargs
        self.assertEqual(options["timeout"].read, 120)
        self.assertFalse(options["trust_env"])
        panel._policies.clear()
        # 用例结束也清缓存，避免假向量污染后续用例。
        self.addCleanup(panel._policies.clear)
        with patch("src.agent.conversation.get_embeddings", return_value=DeterministicFakeEmbedding(size=8)) as factory:
            with patch.object(library, "search", side_effect=AssertionError):
                for query in ("审批制度", "采购制度"):
                    self.assertEqual(len(panel._search(query)), 4)
                factory.assert_called_once()

    # 模拟离线探测，驱动旧页面查单、追问、切换和清空，检查重跑不会重复消费模型消息。
    @patch("urllib.request.urlopen", side_effect=OSError)
    def test_page(self, _offline):
        policy = AIMessage(content="", tool_calls=[
            {"name": "search_policy", "args": {"query": "星湾采购审批"}, "id": "s"}
        ])
        fake = model(order("PO-1001"), AIMessage(content="12800 元"), order("PO-1001"),
                     AIMessage(content="草稿"), policy, AIMessage(content="财务主管"))
        from langchain_core.documents import Document
        with TemporaryDirectory() as temp, patch.object(library, "ROOT", Path(temp)), \
             patch("src.agent.loop.get_chat_model", return_value=fake), \
             patch.object(panel, "_search", return_value=[Document(page_content="财务主管", metadata={"source": "演示"})]):
            app = AppTest.from_file("app.py", default_timeout=30).run()
            app.toggle[0].set_value(False).run()
            app.radio[0].set_value("智能助手").run()
            app.chat_input[0].set_value("查 PO-1001").run()
            self.assertFalse(app.exception)
            app.chat_input[0].set_value("这笔订单应该由谁审批？").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.markdown[-1].value, "财务主管")
            self.assertIn("search_policy", app.expander[-1].label)
            app.radio[0].set_value("知识问答").run()
            app.radio[0].set_value("智能助手").run()
            self.assertEqual(len(app.chat_message), 4)
            self.assertEqual(fake.bind_tools.return_value.invoke.call_count, 6)
            next(b for b in app.button if b.label == "清空对话").click().run()
            self.assertFalse(app.chat_message)
            self.assertFalse(app.exception)
