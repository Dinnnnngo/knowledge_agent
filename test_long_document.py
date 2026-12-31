# unittest 覆盖单文档处理。先读 analysis_plan 的边界，再沿工作流看分批合并，最后检查 HTTP 进度。
"""离线验收分批、引用、受控成本和工作台预览。测试模型只返回虚构内容。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.chains.analysis_plan import plan, preview, AnalysisLimit
from src.chains.long_document import merge_tasks, merge_risks, _merged_check
from src.chains.task_gen import TaskList, Decision
from src.chains.document_output import invoke_document_chain
from src.graph import workflow
from src.llm.selection import Selection, use_model
from src.rag import library
from src.service.api import Backend, fastapi_app


class LongDocument(unittest.TestCase):
    # 混合中文、ASCII 和表情验证原文往返无损。相同文本在不同提供方预算下可能需要不同调用次数。
    def test_unicode_coverage(self):
        for text in ["A"*4501, "甲"*4501, "🔎中文abc"*2100, ("背景。" * 299 + "\n\n测试。")*10]:
            work = plan(text, "summary", "local")
            self.assertEqual("".join(work.parts), text)
            # encode 后比较 UTF-8 字节数，不能用字符数代替。拼回原文的断言还会发现遗漏或重复的分隔符。
            self.assertTrue(all(len(s.encode()) <= 5600 for s in work.parts))
            self.assertGreater(work.calls, 1)
            self.assertEqual(plan(text,"summary","qwen4").calls, 1)

    # 覆盖全文长度、批次数及任务条目带来的预算限制，并保留一条能成功规划任务的对照。
    def test_bounds(self):
        with self.assertRaises(AnalysisLimit):
            plan("a"*120001, "risk", "qwen4")
        with self.assertRaises(AnalysisLimit):
            plan("长"*50000, "summary", "local")
        with self.assertRaises(AnalysisLimit):
            plan("a。"*433, "task", "local")
        self.assertEqual(plan("a。"*19, "task", "local").calls, 2)

    # 强制触发多层合并，核对尾部标记、实际调用次数和第二层阶段通知，避免只验证最终结果非空。
    def test_multiple_levels(self):
        text = "甲" * 20000 + "结尾要点"
        events, calls = [], []
        # 接收 LangChain 渲染后的提示，记录每次调用，仅当输入包含末尾标记时才向下游传递它。
        def fake(prompt):
            calls.append(str(prompt))
            return AIMessage(content="结尾要点" if "结尾要点" in str(prompt) else "中间材料")
        expected = plan(text, "summary", "local")
        # RunnableLambda 将 Python 函数包装成可接入管道的节点，替换模型后仍走真实工作流。
        with patch("src.chains.long_document.get_chat_model", return_value=RunnableLambda(fake)), \
                use_model(Selection(on_stage=events.append)):
            result = workflow.run_summary({"document_content":text})
        self.assertEqual(result["result"], "结尾要点")
        self.assertEqual(len(calls), expected.calls)
        self.assertTrue(any("第 2 层" in message for message in events))

    # 返回内容虽非空，结束原因却是长度耗尽。要求重试后仍然截断就报错，不能交付半段正文。
    def test_no_truncated_result(self):
        chain=Mock()
        chain.invoke.return_value=AIMessage(content="半段",response_metadata={"done_reason":"length"})
        with self.assertRaises(ValueError):
            invoke_document_chain(chain, "原文")
        self.assertEqual(chain.invoke.call_count, 2)

    # 用同一个校验闭包比较相近的字段值，错误时应提示原值，完全一致时不应误报。
    def test_field_drift(self):
        check = _merged_check("归档时返回 type=archive_record。", "")
        self.assertIn("type=archive_record", check("使用 `type=archive`"))
        self.assertFalse(check("使用 `type=archive_record`"))

    # 从助手发起全文总结，模拟模型选择工具，验证最终回答能覆盖首批以外的结论。
    def test_agent_routes_whole_document(self):
        from src.agent.conversation import ask
        from test_agent_loop import call, scripted
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root))
        path = library.save_upload("计划.txt", ("示例。" * 1700 + "结论在末段。").encode())
        fake = scripted(AIMessage(content="",tool_calls=[call("summarize_document")]))
        # 提示中包含末段文本时才生成带结论的模拟消息。如果中途截断，最后的断言就会失败。
        def compress(prompt):
            return AIMessage(content="项目摘要：结论在末段。" if "末段" in str(prompt) else "项目背景")
        with patch("src.chains.long_document.get_chat_model", return_value=RunnableLambda(compress)):
            answer = ask("总结这份文档", None, selected=path, model=fake)
        self.assertEqual(answer.result.reason, "final")
        self.assertIn("末段", answer.answer)

    # 两批共享同一任务，合并时应去重，同时保留第二批内的条件任务和未触发依据。
    def test_task_numbering(self):
        # 按本批行数返回结构化分类。source 与 status_source 均从 1 开始，指向本批中的原文行。
        def classify(lines):
            if len(lines)==1:
                return TaskList(decisions=[Decision(source=1,kind="当前待办",priority="中")])
            return TaskList(decisions=[
                Decision(source=1,kind="当前待办",priority="中"),
                Decision(source=2,kind="条件任务",condition="若延误",status="未触发",status_source=3),
                Decision(source=3,kind="背景")])
        with patch("src.chains.long_document.classify_tasks",side_effect=classify):
            result=merge_tasks([["请提交清单。"], ["请提交清单。","若延误请通知。","当前未延误。"]])
        self.assertEqual(result.count("请提交清单。"),1)
        self.assertIn("原文：当前未延误。",result)

    # 检查跨批相同风险的合并、错误引文修正，以及纠错后仍无法取证时整轮失败。
    def test_risk_evidence(self):
        model=Mock()
        # 将传入文本放进风险证据字段并包装成 AIMessage，其他字段保持固定，便于单独验证证据影响。
        def item(text):
            return AIMessage(content=json.dumps({"risks":[dict(
                risk="延期",quote=text,impact="验收滞后",gap="工期未知",action="核实工期")]}))
        with patch("src.chains.long_document.get_chat_model",return_value=model):
            # side_effect 列表按调用顺序逐条返回，先故意给出不存在的引文，再让纠错和下一批分别成功。
            model.bind.return_value.invoke.side_effect=[item("不存在"),item("甲未交"),item("乙未交")]
            answer=merge_risks(["甲未交","乙未交"])
            self.assertEqual(answer.count("**风险"),1)
            self.assertIn("第 2 部分",answer)
            self.assertNotIn("不存在",answer)
            model.bind.return_value.invoke.side_effect=[
                AIMessage(content=item("周五交付").content.replace("工期未知", "本周五前核对")),
                item("周五交付")]
            self.assertNotIn("本周五前",merge_risks(["周五交付"]))
            model.bind.return_value.invoke.side_effect=[item("甲未交"),item("不存在"),item("仍不存在")]
            with self.assertRaises(ValueError):
                merge_risks(["甲未交","乙未交"])

    # 用进程内 FastAPI 客户端核对预估字符数、非法 ID 拦截及分批总结的 SSE 事件内容。
    def test_preview_and_stream(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(library,"ROOT",root/"library"))
        path=library.save_upload("项目.md", ("项目。"*1600).encode())
        c=self.enterContext(TestClient(fastapi_app(Backend(root/"test.sqlite"))))
        c.headers.update({"X-KA-Client":"workspace"})
        body=dict(document_id=path.parent.name,provider="local")
        info=c.post("/api/documents/plan",json=body).json()
        self.assertEqual(info["chars"],4800)
        self.assertEqual(preview(path,"qwen4")["summary"]["calls"],1)
        self.assertEqual(c.post("/api/documents/plan",json=dict(body,document_id="../a")).status_code,422)
        with patch("src.chains.long_document.get_chat_model",return_value=RunnableLambda(lambda _: AIMessage(content="项目摘要"))):
            response=c.post("/api/chat/stream",json=dict(body,mode="summary",thread_id="a",question="总结"))
        # 这里检查完整响应中具有阶段提示和最终正文，没有测量事件到达的实时性。
        self.assertIn("正在总结第 1/",response.text)
        self.assertIn("正在生成全文总结",response.text)
        self.assertIn("event: result",response.text)
        self.assertIn("项目摘要",response.text)


if __name__ == "__main__":
    unittest.main()
