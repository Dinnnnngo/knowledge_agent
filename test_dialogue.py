# 从 ask 的 thread_id 和 mode 读起，对照制度、业务与文档追问如何选用历史。模型替身用于观察实际传入的上下文。
"""通过真实 API 检查模块记忆和引用边界，模型调用由桩替代。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.service.api import Backend, fastapi_app
from src.rag import library


class Dialogue(TestCase):
    # 每个测试初始化自己的后端及客户端，避免把上一例历史误当作本轮记忆。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root / "docs"))
        self.client = self.enterContext(TestClient(fastapi_app(Backend(root / "test.sqlite"))))
        self.client.headers["X-KA-Client"] = "workspace"

    # 把模式、问题、会话和可选字段组合成请求，返回反序列化后的响应对象。
    def ask(self, mode, q, sid="one", **kw):
        return self.client.post("/api/chat", json=dict(thread_id=sid, mode=mode,
                                question=q, **kw)).raise_for_status().json()

    # 交错会话和模块，检查追问能接续本范围的主题，旧回答不会被重新当作证据。
    @patch("src.service.dialogue.answer_question", return_value="见原文。[片段1]")
    def test_sessions(self, answer):
        self.ask("policy", "星湾采购满万元谁审批？")
        self.ask("agent", "云川退货单由谁复核？")
        self.assertIn("无法确定", self.ask("policy", "八千呢？", sid="two")["answer"])
        result = self.ask("policy", "那八千呢？")
        self.assertTrue(result["sources"][0]["cited"])
        self.assertEqual(result["sources"][0]["source"], "星湾采购小额.txt")
        self.assertNotIn("见原文", answer.call_args.args[1])
        self.assertIn("无法确定", self.ask("policy", "云川呢？")["answer"])
        self.assertIn("仓储主管", self.ask("agent", "星湾呢？")["answer"])
        self.assertEqual(answer.call_count, 2)
        rows = self.client.post("/api/sessions/list", json=dict(mode="agent")).json()
        self.assertEqual([(r["title"], r["turn_count"]) for r in rows], [("云川退货单由谁复核？", 2)])

    # 模拟生成结果引用不合法，验证退回可核对的制度原文并遵守企业筛选。
    @patch("src.service.dialogue.answer_question", side_effect=ValueError("回答缺少有效引用"))
    def test_failed_citation(self, answer):
        result = self.ask("policy", "采购满一万元谁审批", company="云川")
        self.assertEqual(result["reason"], "invalid_citation")
        self.assertIn("运营总监", result["answer"])
        self.assertEqual([p["source"] for p in result["sources"] if p["cited"]], ["云川采购审批.txt"])
        self.assertFalse(self.ask("policy", "星湾呢", company="云川")["sources"])
        answer.assert_called_once()

    # 检查域外字段和写操作请求均受限制，业务查询本身不产生审批申请。
    def test_no_cross_domain(self):
        for mode, fields in [("qa", {"company": "星湾"}), ("agent", {"order_id": "PO-1001"}),
                             ("policy", {"document_id": "a"*64}), ("business", {"document_ids": ["a"*64]})]:
            data = dict(thread_id="one", mode=mode, question="查询", **fields)
            self.assertEqual(self.client.post("/api/chat", json=data).status_code, 422)
        self.assertIn("单号", self.ask("business", "那这单呢？")["answer"])
        self.assertIn("只读", self.ask("business", "请审批 PO-1001")["answer"])
        self.assertEqual(self.client.post("/api/approvals", json={"thread_id":"one"}).json(), [])

    # 固定活动版本后检查传给文档工具的问题。范围或版本变化时必须切断原先的指代关系。
    @patch("src.rag.library.active", return_value={"version":"abc"})
    @patch("src.service.chat.execute_document", return_value={"intent":"qa", "answer":"不应回填"})
    def test_document_boundaries(self, execute, active):
        self.ask("qa", "青禾项目的负责人是谁？")
        self.ask("qa", "那预算呢？")
        # call_args.args 是最近一次调用的位置实参元组，索引 2 对应真正用于检索的问题。
        self.assertIn("青禾", execute.call_args.args[2])
        self.assertNotIn("不应回填", execute.call_args.args[2])
        self.ask("qa", "什么时候验收？")
        self.assertIn("青禾", execute.call_args.args[2])
        self.ask("qa", "那预算呢？", document_ids=["a"*64])
        self.assertEqual(execute.call_args.args[2], "那预算呢？")
        active.return_value = {"version":"def"}
        self.ask("qa", "那时间呢？", document_ids=["a"*64])
        self.assertEqual(execute.call_args.args[2], "那时间呢？")
        self.ask("qa", "山河的负责人是谁？", document_ids=["a"*64])
        self.assertEqual(execute.call_args.args[2], "山河的负责人是谁？")
