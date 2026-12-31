# 从已选文件和原问题读起，跟踪 execute_document 到图节点，再看证据编号、拒答和异常映射。
"""使用原图路由与临时虚构文件，在模型调用和检索边界替换为测试桩。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
from langchain_core.documents import Document
from pydantic import ValidationError

from src.agent.documents import DOC_TOOLS, execute_document
from src.graph import workflow
from src.rag import library


class DocumentToolsTests(unittest.TestCase):
    # 构造一个可选文件和两个顺序固定的候选片段，让正确答案故意落在第二段。
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(library, "ROOT", self.root))
        self.path = library.save_upload("演示.md", "星岛计划，周五上线。".encode())
        self.question = "总结里写的上线时间是哪天？"
        self.docs = [Document(page_content="星岛预算。", metadata={"source": "预算.md"}),
                     Document(page_content="周五上线。", metadata={
                         "source": str(self.root / "计划.pdf"), "page": 2})]

    # 给定模拟的模型正文，替换检索与回答边界，检查真实检索入参并返回工具结果。
    def qa(self, answer):
        with patch.object(workflow, "search", return_value=self.docs) as search, \
                patch.object(workflow, "answer_question", return_value=answer):
            result = execute_document("knowledge_qa", {}, self.question, self.path)
            search.assert_called_once_with(self.question)
            return result

    # 工具对模型不开放文件路径等参数。越界输入必须在构图前被拒绝。
    def test_no_model_arguments(self):
        self.assertEqual(len(DOC_TOOLS), 4)
        with patch.object(workflow, "build_workflow") as build:
            for name, tool in DOC_TOOLS.items():
                self.assertEqual(tool.args, {})
                with self.assertRaises(ValidationError):
                    tool.invoke({"path": "outside.txt"})
                for args in ({"question": "替换问题"}, {"file_path": str(self.path)}, None):
                    self.assertEqual(execute_document(name, args, self.question, self.path)["error"],
                                     "invalid_arguments")
            build.assert_not_called()

    # 替换终端分析函数，逐条验证路由选择和传给链的原始文档内容。
    def test_all_analysis_routes(self):
        for name, intent in (("summarize_document", "summary"), ("generate_tasks", "task"),
                             ("extract_risks", "risk")):
            with patch.object(workflow, name, return_value="演示输出") as chain:
                result = DOC_TOOLS[name].invoke({}, config={"configurable": {
                    "selected": self.path, "question": self.question}})
                args = (self.question,) if intent == "summary" else ()
                chain.assert_called_once_with("星岛计划，周五上线。", *args)
                self.assertEqual(result, {"answer": "演示输出", "intent": intent, "passages": [],
                                          "source": f"演示.md · {self.path.parent.name[:6]}"})

    # 缺少文件或传入库外路径时不能进入工作流，防止绕过已上传文件范围。
    def test_missing_or_external_selection(self):
        outside = self.root / "outside.md"
        outside.write_text("虚构正文", encoding="utf8")
        with patch.object(workflow, "build_workflow") as build:
            for path in (None, outside, self.path.with_name("gone.md")):
                result = execute_document("extract_risks", {}, self.question, path)
                self.assertEqual(result["error"], "missing_document")
            build.assert_not_called()

    # 提问中出现的文件名不能覆写实际选择，另以匹配文件名为对照。
    def test_named_document_does_not_override_selection(self):
        with patch.object(workflow, "build_workflow") as build:
            result = execute_document("generate_tasks", {}, "请拆解另一份.txt的任务", self.path)
            self.assertEqual(result["error"], "document_mismatch")
            build.assert_not_called()
        with patch.object(workflow, "generate_tasks", return_value="待办") as tasks:
            result = execute_document("generate_tasks", {}, "请拆解演示.MD的任务", self.path)
            self.assertEqual(result["answer"], "待办")
            tasks.assert_called_once()

    # 未建库时明确报错，检查没有偷偷建库或继续生成。
    def test_missing_library(self):
        with patch.object(library, "rebuild") as rebuild, patch.object(workflow, "answer_question") as chain:
            result = execute_document("knowledge_qa", {}, self.question, None)
            self.assertEqual(result["error"], "missing_library")
            rebuild.assert_not_called()
            chain.assert_not_called()

    # 回复中的片段编号要对应原始候选顺序，保留文件名和可用页码。
    def test_original_question_and_citation_order(self):
        result = self.qa("周五上线。[片段2]")
        self.assertEqual(result["source"], "知识库")
        self.assertEqual(result["passages"], [
            {"source": "预算.md", "page": None, "text": "星岛预算。", "cited": False},
            {"source": "计划.pdf", "page": 2, "text": "周五上线。", "cited": True},
        ])

    # 区分明确拒答和缺少有效引用的断言。前者可展示，后者应按引用错误处理。
    def test_no_evidence(self):
        result = self.qa("根据当前文档内容，无法确定。[片段2]")
        self.assertEqual(result["answer"], "根据当前文档内容，无法确定。")
        self.assertFalse(any(p["cited"] for p in result["passages"]))
        for answer in ("周三", "周三[片段3]", "周三[片段1][片段0]"):
            self.assertEqual(self.qa(answer)["error"], "invalid_citation")

    # 部分内容有依据时保留已回答部分，不能因为另一部分无法确认就丢掉全部引用。
    def test_partial_answer_keeps_supported_part(self):
        answer = "周五上线。[片段2] 预算无法确定。"
        result = self.qa(answer)
        self.assertEqual(result["answer"], answer)
        self.assertTrue(result["passages"][1]["cited"])

    # 用异常输入检查分析链之前的限制，失败回复不应暴露本机路径。
    def test_input_limits(self):
        for text, code in ((" ", "empty_document"), ("甲" * 120001, "document_too_long")):
            self.path.write_text(text, encoding="utf8")
            with patch.object(workflow, "summarize_document") as chain:
                result = execute_document("summarize_document", {}, self.question, self.path)
                self.assertEqual(result["error"], code)
                self.assertNotIn(str(self.root), str(result))
                chain.assert_not_called()

    # 分别模拟空白正文和检索异常，验证对外错误码与内部异常细节分离。
    def test_errors_hide_paths(self):
        self.assertEqual(self.qa("  ")["error"], "empty_answer")
        for error, code in ((httpx.ReadTimeout(str(self.path)), "tool_timeout"),
                            (RuntimeError(str(self.path)), "tool_error")):
            with patch.object(workflow, "search", side_effect=error):
                result = execute_document("knowledge_qa", {}, self.question, None)
                self.assertEqual(result["error"], code)
                self.assertNotIn(str(self.root), result["message"])


if __name__ == "__main__":
    unittest.main()
