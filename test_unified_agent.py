# 先读 ask 怎样区分业务与文档问题，再看工具选择约束和旧版 app.py 回显。模拟选择只验证分发后的行为。
"""隔离验证网页自然语言入口、原工作流和数据边界。真实模型另按 README 演示。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.agent.conversation import ask
from src.agent.documents import DOC_TOOLS
from src.graph import workflow
from src.rag import library
from test_agent_loop import call, scripted


# 给定工具名及参数，返回包含一项调用的模型消息，复用 test_agent_loop 的请求格式。
def choose(name, **args):
    return AIMessage(content="", tool_calls=[call(name, **args)])


class TestUnifiedAgent(unittest.TestCase):
    # 把文档根目录指向临时目录，生成一份合法的已选文件。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root))
        self.path = library.save_upload("project.txt", "运维组周五完成交接。".encode())

    # 逐项模拟选中三种分析工具，核对图收到正文，工具结论直接用于回答。
    def test_model_selects_and_graph_returns_verbatim(self):
        for question, tool, function in (
            ("帮我概括它的重点", "summarize_document", "summarize_document"),
            ("列出要办的事情", "generate_tasks", "generate_tasks"),
            ("帮忙找找有什么隐患", "extract_risks", "extract_risks"),
        ):
            fake = scripted(choose(tool))
            with self.subTest(tool), patch.object(workflow, function, return_value="周五 · 原文结论") as chain:
                turn = ask(question, "PO-1001", selected=self.path, model=fake)
                self.assertEqual({t.name for t in fake.bind_tools.call_args.args[0]}, set(DOC_TOOLS))
                self.assertEqual(turn.answer, "周五 · 原文结论")
                self.assertEqual(turn.result.trace[0]["name"], tool)
                self.assertEqual(turn.result.steps, 1)
                self.assertIsNone(turn.order_id)
                # 尾逗号构成单元素元组。*args 展开后仅总结链额外得到用户问题。
                args = (question,) if function == "summarize_document" else ()
                chain.assert_called_once_with("运维组周五完成交接。", *args)

    # 明确限定知识库时，即使问题含单号，也要按原问题检索文档。
    def test_order_reference_in_knowledge_base_is_not_demo(self):
        q = "知识库里的 PO-1001 审批制度是什么？"
        docs = [Document(page_content="由监事审批。", metadata={"source":"规则.pdf","page":3})]
        fake = scripted(choose("knowledge_qa"))
        with patch.object(workflow,"search",return_value=docs) as search, \
             patch.object(workflow,"answer_question",return_value="由监事审批。[片段1]"):
            turn = ask(q, "PO-1001", model=fake)
            search.assert_called_once_with(q)
            self.assertEqual(turn.answer, "由监事审批。[片段1]")
            self.assertIsNone(turn.order_id)

    # 已有单号且追问订单制度时走业务工具，不能误读私人文档。
    def test_order_policy_followups_stay_in_demo(self):
        for q in ("这笔订单按哪个制度文件审批？", "按照采购制度，应该由谁批准？", "根据哪条规定？", "它由谁批准？"):
            fake = scripted(choose("lookup_purchase_order", order_id="PO-1001"),
                            choose("search_policy", query="星湾采购"),
                            AIMessage(content="财务主管"))
            with self.subTest(q), patch.object(workflow, "search") as search:
                turn = ask(q, "PO-1001", model=fake,
                           policy_search=lambda _: [Document(page_content="财务主管", metadata={"source":"制度"})])
                self.assertEqual(turn.order_id, "PO-1001")
                self.assertEqual(turn.answer, "财务主管")
                search.assert_not_called()
                self.assertIn("PO-1001", fake.history[0][1].content)

    # 构造相似文件名和不完整的订单问题，核对缺少所需数据源时没有越界替代。
    def test_source_boundary(self):
        for q in ("星湾采购审批.txt里说了什么？", "青禾项目最终审批人是谁？"):
            fake = scripted(choose("knowledge_qa"))
            with self.subTest(q):
                turn = ask(q, "PO-1001", model=fake)
                self.assertEqual(turn.result.trace[0]["result"]["error"], "missing_library")
                self.assertIsNone(turn.order_id)
        fake = scripted(choose("search_policy", query="星湾采购"), AIMessage(content="此订单已完成。"))
        turn = ask("查一下订单状态", None, model=fake)
        self.assertIn("有效单号", turn.answer)
        self.assertFalse(fake.history)

    # “这笔”也能修饰预算和支出。未选文档时应提示上传，不能启动分析图。
    def test_amount_reference_is_not_an_order(self):
        for q in ("这笔预算有哪些风险？", "总结一下这笔支出"):
            with self.subTest(q), patch.object(workflow, "build_workflow") as graph:
                fake = scripted(choose("extract_risks"))
                turn = ask(q, None, model=fake)
                self.assertIn("上传", turn.answer)
                graph.assert_not_called()

    # 模拟模型越权指定路径、选错工具或并发选多个工具，检查错误类型和工作流调用次数。
    def test_untrusted_tool_selection(self):
        with patch.object(workflow, "build_workflow") as graph:
            for response, reason in (
                (choose("summarize_document", file_path="other.txt"),"tool_error"),
                (choose("lookup_purchase_order",order_id="PO-1001"),"invalid_selection"),
                (AIMessage(content="",tool_calls=[call("generate_tasks","a"),call("extract_risks","b")]),"invalid_selection"),
                (choose("generate_tasks"),"tool_error"),
            ):
                turn = ask("分析所选文档", None, model=scripted(response))
                self.assertEqual(turn.result.reason, reason)
            graph.assert_not_called()

    # 连续两轮只有无依据的数字时应停止，不能把该数字当成检索答案。
    def test_unverified_answer(self):
        raw = AIMessage(content="模型自行给出的数字 100")
        result = ask("培训预算是多少？", None, model=scripted(raw, raw))
        self.assertEqual(result.result.reason, "no_tool_call")
        self.assertNotIn("100", result.answer)
        self.assertEqual(result.result.steps, 2)

    # 用网页重跑验证旧面板保留总结与问答，且被引用的第二段排到前面时仍编号为 2。
    @patch("urllib.request.urlopen",side_effect=OSError)
    def test_page_history_and_sources(self, offline):
        fake = scripted(choose("summarize_document"), choose("knowledge_qa"))
        docs = [Document(page_content="无关内容",metadata={"source":"other.md"}),
                Document(page_content="周五完成交接",metadata={"source":"交接.pdf","page":2})]
        with patch("src.agent.loop.get_chat_model",return_value=fake), \
             patch.object(workflow,"summarize_document",return_value="交接摘要"), \
             patch.object(workflow,"search",return_value=docs), \
             patch.object(workflow,"answer_question",return_value="周五。[片段2]"):
            app = AppTest.from_file("app.py",default_timeout=30).run()
            app.toggle[0].set_value(False).run()
            app.radio[0].set_value("智能助手").run()
            self.assertFalse(app.exception)
            app.chat_input[0].set_value("请总结这份文件").run()
            self.assertEqual(app.markdown[-1].value,"交接摘要")
            other = library.save_upload("other.md", b"other")
            app.run()
            app.selectbox[0].set_value(other).run()
            self.assertTrue(any("文档总结 · project.txt" in x.value for x in app.caption))
            app.chat_input[0].set_value("何时交接？").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.markdown[-1].value,"周五。[片段2]")
            labels = [x.label for x in app.expander]
            self.assertIn("答案引用 · [片段2] 交接.pdf · 第 2 页",labels)
            self.assertIn("其他候选 · [片段1] other.md",labels)
            self.assertEqual(len(fake.history),2)
