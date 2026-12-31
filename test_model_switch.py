# 模型切换集成测试。沿 setUp、Selection、工作流与 ask 观察一次选择如何传到多条生成链，HTTP 回复由测试提供。
# AppTest 指向早期 app.py，只验证该入口的控件与会话逻辑。V3 工作台经服务接口运行，不能据此推断其页面已验收。
"""端到端替换 HTTP 边界。只使用临时资料和假密钥，任何测试都不向供应商发请求。"""
from pathlib import Path
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import httpx
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from src.agent.conversation import ask
from src.graph.workflow import build_workflow
from src.llm.cloud import CloudError, MODELS
from src.llm.selection import Selection, use_model, current_selection
from src.rag import library
from test_cloud import completion


# 给定正文和可选工具名，生成带固定 Token 数的模拟响应，方便核对调用顺序和累计统计。
def reply(text, tool=None):
    calls = None
    if tool:
        calls = [{"type":"function","id":"doc1","function":{"name":tool,"arguments":"{}"}}]
    return completion(text, "tool_calls" if tool else "stop", calls,
                      {"prompt_tokens":50,"completion_tokens":10})


class TestSwitch(unittest.TestCase):
    # 把上传目录和默认配置移到临时目录，拦截云端 POST 及本地客户端。意外切回本地会主动触发断言。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root))
        self.path = library.save_upload("demo.md", "工程组周五提交报告。".encode())
        # 默认文件与进程密钥分别替换。外部指定的 KA_QWEN_CONFIG 路径不在这两项替换范围内。
        self.enterContext(patch("src.llm.credentials.CONFIG", root / ".env"))
        self.enterContext(patch.dict("os.environ", ZHIPU_API_KEY="", DASHSCOPE_API_KEY=""))
        self.post = self.enterContext(patch.object(httpx.Client, "post"))
        self.enterContext(patch("urllib.request.urlopen", side_effect=OSError))
        self.enterContext(patch("src.llm.model.ChatOllama", side_effect=AssertionError("意外调用本地模型")))

    # 检查缺许可、未知平台、空密钥都无法进入生成块。随后故意在内层抛错，验证退出后逐层恢复原模型。
    def test_consent_and_reset(self):
        for selection in (Selection("glm", "demo"), Selection("unknown", "demo", True),
                          Selection("qwen", "", True)):
            with self.assertRaises(ValueError), use_model(selection):
                self.fail()
        self.post.assert_not_called()
        first, second = Selection("glm","DEMO_KEY",True), Selection("qwen","B",True)
        with use_model(first):
            with self.assertRaises(ValueError), use_model(second):
                self.assertIs(current_selection(), second)
                raise ValueError()
            self.assertIs(current_selection(), first)
        self.assertIsNone(current_selection())
        self.assertNotIn("DEMO_KEY",repr(first))

    # 遍历 MODELS 中的提供方。一次选择下依次执行四路图和智能助手，核对请求型号、生成结果、用量与估算。
    def test_both_providers_cross_graph(self):
        graph = build_workflow()
        for provider in MODELS:
            choice = Selection(provider,"fake",True)
            self.post.reset_mock()
            # side_effect 列表每次请求消费一项。前四项对应图的四路，最后两项分别模拟助手选工具和工具内生成。
            self.post.side_effect = [
                reply("周五提交报告。"),
                reply(json.dumps({"decisions":[{"source":1,"kind":"当前待办","priority":"中"}]},ensure_ascii=False)),
                reply("风险原文依据：周五提交。影响待核实。信息缺口：进度。建议：核实提交进度。"),
                reply("周五。[片段1]"),
                reply("", "summarize_document"), reply("周五提交。"),
            ]
            docs = [Document(page_content="周五提交。",metadata={"source":"demo.md"})]
            # 固定 QA 检索结果，将模型切换与向量检索解耦。此处验证片段引用能穿过图，不评估真实召回率。
            with self.subTest(provider), use_model(choice), patch("src.graph.workflow.search",return_value=docs):
                for mode, expected in [("summary","周五"),("task","优先级"),("risk","影响"),("qa","片段1")]:
                    result = graph.invoke(dict(intent=mode, user_query="何时提交？",file_path=str(self.path)))
                    self.assertIn(expected,result["result"])
                turn = ask("总结所选文档", None, selected=self.path)
                self.assertEqual(turn.answer,"周五提交。")
                self.assertEqual(turn.result.trace[0]["name"],"summarize_document")
            self.assertEqual(self.post.call_count,6)
            self.assertTrue(all(c.kwargs["json"]["model"]==choice.label for c in self.post.call_args_list))
            self.assertEqual((choice.usage.calls,choice.usage.reported,choice.usage.input_tokens,
                              choice.usage.output_tokens),(6,6,300,60))
            if provider=="qwen4":
                self.assertAlmostEqual(choice.usage.list_cost(provider),0.000264)
            if provider=="qwen":
                self.assertAlmostEqual(choice.usage.list_cost(provider),0.000402)

    # 先让调度成功，再让总结工具内部遇到限流，验证失败归到工具阶段并且调用结束后模型上下文已还原。
    def test_cloud_error_inside_tool(self):
        choice = Selection("glm","fake",True)
        self.post.side_effect = [reply("", "summarize_document"), httpx.Response(429,json={})]
        with use_model(choice):
            turn = ask("概括文档",None,selected=self.path)
        self.assertIn("429",turn.answer)
        self.assertEqual(turn.result.reason,"tool_error")
        self.assertEqual(self.post.call_count,2)
        self.assertIsNone(current_selection())

    # 先核对截断时仍统计用量，再验证旧页面拒绝超长文件。末尾请求总数仍为一次，说明超限拦截发生在新请求前。
    def test_truncation_usage_and_length_warning(self):
        choice = Selection("qwen","fake",True)
        self.post.return_value = completion("", "length", usage={"prompt_tokens":50,"completion_tokens":10})
        with use_model(choice):
            result=ask("总结文档",None,selected=self.path)
        self.assertIn("截断",result.answer)
        self.assertEqual((choice.usage.reported,choice.usage.input_tokens,choice.usage.output_tokens),(1,50,10))
        self.path.write_text("甲"*120001,encoding="utf8")
        app = AppTest.from_file("app.py",default_timeout=30).run()
        app.radio[0].set_value("文档总结").run()
        app.toggle[0].set_value(True).run()
        app.selectbox(key="cloud_provider").set_value("glm").run()
        app.text_input(key="key_glm").set_value("fake").run()
        app.checkbox(key="agree_glm").check().run()
        next(b for b in app.button if b.label=="生成文档总结").click().run()
        self.assertIn("120,000",app.error[0].value)
        self.assertEqual(self.post.call_count,1)

    # 用单题和临时报告目录验证命令行比较流程。拒绝时不取密钥，认证失败不产报告，成功后续跑能复用结果。
    def test_comparison_opt_in_and_mocked_report(self):
        import compare_models as cli
        from src.evaluation import expanded
        case = expanded.EXPANDED_CASES[0]
        source, term = case.facts[0]
        folder = library.ROOT / "reports"
        sample = [Document(page_content="虚构语料",metadata={"source":source})]
        # nullcontext 替代临时建库，固定检索结果和用户输入，集中检查授权、报告保存与断点恢复。
        with patch.object(cli,"REPORTS",folder), patch.object(expanded,"demo_library",side_effect=nullcontext), \
             patch.object(expanded,"search",return_value=sample), patch.object(expanded,"EXPANDED_CASES",(case,)), \
             patch("builtins.input",side_effect=["no","YES","YES","YES"]), \
             patch("getpass.getpass",return_value="FAKE_ONLY") as key, patch("builtins.print"):
            cli.run("glm")
            key.assert_not_called()
            self.post.assert_not_called()
            self.post.side_effect=[httpx.Response(401,json={}),reply(term+"[片段1]")]
            with self.assertRaises(CloudError):
                cli.run("glm")
            path=folder/"comparison_glm.json"
            self.assertFalse(path.exists())
            cli.run("glm")
            cli.run("glm",resume=True)
            raw=path.read_text(encoding="utf8")
            self.assertNotIn("FAKE_ONLY",raw)
            result=json.loads(raw)
            self.assertEqual(result["chat"],MODELS["glm"])
            self.assertEqual(result["usage"]["input_tokens"],50)
            self.assertEqual(result["counts"]["both"],1)
            self.assertEqual(self.post.call_count,2)
            with self.assertRaises(ValueError):
                cli.run("glm")

    # 伪造本地服务返回的异常状态结构，验证页面仍能切到云端设置，只显示警告而不发起模型生成。
    def test_bad_local_status_does_not_block_cloud(self):
        with patch("urllib.request.urlopen") as status:
            status.return_value.__enter__.return_value.read.return_value = b'{"unexpected":true}'
            app = AppTest.from_file("app.py",default_timeout=30).run()
            app.toggle[0].set_value(True).run()
            app.selectbox(key="cloud_provider").set_value("glm").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("状态响应异常" in x.value for x in app.warning))
            self.assertFalse(app.text_input(key="key_glm").value)
            self.post.assert_not_called()

    # 用虚构配置触发千问 4 预选，核对同意框仍未勾选，连接按钮禁用且无生成请求。
    def test_configured_primary_requires_consent(self):
        with patch.dict("os.environ", DASHSCOPE_API_KEY="fake-only"):
            app = AppTest.from_file("app.py", default_timeout=30).run()
            self.assertTrue(app.toggle[0].value)
            self.assertEqual(app.selectbox(key="cloud_provider").value, "qwen4")
            self.assertFalse(app.checkbox(key="agree_qwen4").value)
            self.assertTrue(next(b for b in app.button if b.label=="测试连接").disabled)
            self.post.assert_not_called()

    # 已知单号时检查千问 4 仅在第一轮强制查单。即便下一轮模型给出正文，未知订单仍应以工具错误为准。
    def test_qwen4_lookup_first_step_only(self):
        from test_cloud import invocation
        call = invocation('{"order_id":"PO-9999"}')
        call["function"]["name"] = "lookup_purchase_order"
        self.post.side_effect = [
            completion("", "tool_calls", [call]),
            reply("不可信回答"),
        ]
        with use_model(Selection("qwen4", "fake", True)):
            t = ask("查一下 PO-9999 的状态。", "PO-1001")
        # 从 Mock 的调用列表还原两次请求体，对比工具白名单和强制选择字段，避免后续轮次被锁在查单操作。
        a, b = [x.kwargs["json"] for x in self.post.call_args_list]
        self.assertEqual(a["tool_choice"]["function"]["name"], "lookup_purchase_order")
        self.assertEqual([t["function"]["name"] for t in a["tools"]], ["lookup_purchase_order"])
        self.assertEqual({t["function"]["name"] for t in b["tools"]}, {"lookup_purchase_order", "search_policy"})
        self.assertNotIn("tool_choice", b)
        self.assertEqual(len(t.result.trace), 1)
        self.assertIn("未找到", t.answer)
        self.assertIsNone(t.order_id)

    # 模拟模型忽略查单要求，验证应用会自行补查合法单号、标明来源，并在编号格式错误时提前拦截。
    def test_qwen4_missing_call(self):
        self.post.return_value = reply("单号错误")
        with use_model(Selection("qwen4", "fake", True)):
            for order, expected in [("PO-9999","未找到"), ("PO-1002","3800")]:
                t = ask("查 " + order, "PO-1001")
                self.assertEqual(len(t.result.trace), 1)
                self.assertEqual(t.result.trace[0]["origin"], "application")
                self.assertIn(expected,t.answer)
            self.assertIsNone(ask("查 PO-99", "PO-1001").result)
        self.assertEqual(self.post.call_count, 2)

    # 模拟选择千问 4 后的连接检查。核对点击之前未提交，点击之后发往正确型号并在页面显示估算。
    def test_qwen4_page(self):
        self.post.return_value = reply("连接正常")
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.toggle[0].set_value(True).run()
        self.assertEqual(app.selectbox(key="cloud_provider").value, "qwen4")
        self.assertFalse(app.text_input(key="key_qwen4").value)
        app.text_input(key="key_qwen4").set_value("fake-only").run()
        app.checkbox(key="agree_qwen4").check().run()
        self.post.assert_not_called()
        next(b for b in app.button if b.label=="测试连接").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "qwen4-35b-a3b")
        self.assertTrue(any("按标价估算" in c.value for c in app.caption))

    # 按用户操作顺序验证旧页许可、连接测试和正式总结的边界。切换平台后检查凭证隔离与历史模型标签。
    def test_streamlit_guard(self):
        self.post.side_effect=[reply("OK"),reply("周五提交。")]
        app = AppTest.from_file("app.py",default_timeout=30).run()
        app.radio[0].set_value("文档总结").run()
        app.toggle[0].set_value(True).run()
        app.selectbox(key="cloud_provider").set_value("glm").run()
        # 按文字在当前重跑后的按钮列表中查找控件，返回首个匹配项，避免依赖页面上的固定序号。
        def button(label):
            return next(b for b in app.button if b.label==label)
        self.assertTrue(button("生成文档总结").disabled)
        app.text_input(key="key_glm").set_value("mock-glm-only").run()
        self.assertTrue(button("测试连接").disabled)
        app.checkbox(key="agree_glm").check().run()
        self.post.assert_not_called()
        button("测试连接").click().run()
        self.assertNotIn("工程组",str(self.post.call_args))
        button("生成文档总结").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.markdown[-1].value,"周五提交。")
        self.assertTrue(any("2 次模型请求" in c.value for c in app.caption))
        app.selectbox(key="cloud_provider").set_value("qwen").run()
        self.assertFalse(app.text_input(key="key_qwen").value)
        self.assertTrue(button("测试连接").disabled)
        app.toggle[0].set_value(False).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("glm-4.7-flash" in c.value for c in app.caption))
        self.assertEqual(self.post.call_count,2)
        self.assertIsNone(current_selection())
