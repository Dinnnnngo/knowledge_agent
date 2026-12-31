# 历史回归脚本。先读 setUp 的替身，再区分云端退避、文档输出纠正、用户主动换模型这三种重试。
# 前两类覆盖 V3 仍复用的后端。末尾 AppTest 驱动早期 app.py，覆盖范围限于旧页面。
"""V2.5 回归。所有网络均为模拟，临时配置仅使用占位符。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch, call

import httpx
from langchain_core.messages import AIMessage
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest
from src.agent.conversation import DemoPolicyIndex
from src.llm import credentials
from src.llm.cloud import CloudError
from src.llm.model import get_chat_model
from src.llm.selection import Selection, use_model
from src.chains.document_output import invoke_document_chain
from src.chains.quality import risk_check, summary_checks
from src.chains.qa import answer_question
from src.chains.task_gen import TaskList, render_tasks
from src.rag import library
from test_cloud import completion


class Regression(unittest.TestCase):
    # 每例使用独立目录和占位配置，拦截生成 POST 与等待函数。选择 GLM 并绑定通知回调，才会启用适配器的退避分支。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root))
        # 这里只替换默认配置路径。显式的 KA_QWEN_CONFIG 会覆盖千问 4 默认路径，运行时要留意外部环境。
        self.enterContext(patch.object(credentials, "CONFIG", root / ".env"))
        self.enterContext(patch.dict(os.environ, ZHIPU_API_KEY="", DASHSCOPE_API_KEY=""))
        credentials.CONFIG.write_text("ZHIPU_API_KEY=demo-key", encoding="utf8")
        self.post = self.enterContext(patch.object(httpx.Client, "post"))
        self.sleep = self.enterContext(patch("src.llm.cloud.time.sleep"))
        self.notice = Mock()
        self.choice = Selection("glm", "demo-key", True, on_retry=self.notice)

    # 分别核对文件读取、进程值优先级和平台隔离，并检查 Selection 的调试表示是否隐藏密钥。
    def test_credentials(self):
        self.assertEqual(credentials.configured_key("glm"), "demo-key")
        self.assertFalse(credentials.configured_key("qwen4"))
        with credentials.CONFIG.open("a", encoding="utf8") as f:
            f.write("\nDASHSCOPE_API_KEY=demo-bailian\n")
        self.assertEqual(credentials.configured_key("qwen4"), "demo-bailian")
        self.assertEqual(credentials.configured_key("glm"), "demo-key")
        os.environ["DASHSCOPE_API_KEY"] = "demo-override"
        self.assertEqual(credentials.configured_key("qwen4"), "demo-override")
        os.environ["ZHIPU_API_KEY"] = "process"
        self.assertEqual(credentials.configured_key("glm"), "process")
        self.assertFalse(credentials.configured_key("qwen"))
        self.assertFalse(credentials.configured_key("local"))
        self.assertNotIn("demo-key", repr(self.choice))

    # 安排连续三次临时失败后成功，核对等待计划和通知脱敏。等待秒数来自模拟调用参数，不代表真实测试墙钟时间。
    def test_retry_recovers(self):
        self.post.side_effect = [httpx.Response(429), httpx.ConnectError("hidden"),
                                 httpx.Response(503), completion("完成")]
        with use_model(self.choice):
            self.assertEqual(get_chat_model().invoke("测试").content, "完成")
        self.assertEqual(self.sleep.call_args_list, [call(12), call(25), call(50)])
        self.assertEqual(self.choice.usage.wait_s, 87)
        # LangChain 只启动一次生成，内部可以发起多次 HTTP 尝试。统计层应把生成次数和额外网络重试分开。
        self.assertEqual(self.choice.usage.calls, 1)
        self.assertNotIn("hidden", str(self.notice.call_args_list))

    # 让每次请求都被限流，验证首次请求加三次重试后抛错，避免无限等待。
    def test_limit(self):
        self.post.return_value = httpx.Response(429)
        with use_model(self.choice), self.assertRaisesRegex(CloudError, "429"):
            get_chat_model().invoke("测试")
        self.assertEqual(self.post.call_count, 4)
        self.assertEqual(self.choice.usage.retries, 3)

    # 认证、权限和余额错误应直接失败。即便状态码同为 429，明确的余额错误码也要优先于通用限流处理。
    def test_permanent(self):
        for response in [httpx.Response(401), httpx.Response(403),
                         httpx.Response(429, json={"error":{"code":1113}})]:
            self.post.return_value = response
            with use_model(self.choice), self.assertRaises(CloudError):
                get_chat_model().invoke("测试")
        self.assertEqual(self.post.call_count, 3)
        self.sleep.assert_not_called()

    # 用预定模型消息验证摘要漏信息时带纠正意见再生成，并检查风险建议只是占位文字时能否拒收。
    def test_quality(self):
        source = "负责人为赵宁。验收差错率不高于千分之二。"
        check = summary_checks(source, "关注负责人、验收")
        chain = Mock()
        chain.invoke.side_effect = [AIMessage(content="已验收。"), AIMessage(content=source)]
        self.assertEqual(invoke_document_chain(chain, source, check), source)
        self.assertIn("赵宁", chain.invoke.call_args.args[0]["correction"])
        prefix = "原文依据：密钥缺失。影响：延期。信息缺口：交付人。\n建议关注点：\n"
        # risk_check 返回的是待纠正问题。真值表示发现问题，具体且可执行的建议才应得到假值。
        for item in ("风险1", "跟进风险2", "**跟进风险 1**"):
            self.assertTrue(risk_check(prefix + "- 建议1：" + item))
        self.assertFalse(risk_check(prefix + "确认密钥的交付状态。"))
        chain.invoke.side_effect = None
        chain.invoke.return_value = AIMessage(content=prefix + "风险1")
        with self.assertRaisesRegex(ValueError, "输出校验失败"):
            invoke_document_chain(chain, source, risk_check)
        # 这里沿用同一个 Mock，次数包含前面的摘要调用和后面的风险调用，不能解释为单个任务尝试四次。
        self.assertEqual(chain.invoke.call_count, 4)

    # 替换 QA 链工厂让模型先返回越界引用，随后改正。另测规范化拒答和始终没有引用时的失败路径。
    @patch("src.chains.qa.build_qa_chain")
    def test_citation(self, factory):
        docs = [Document(page_content="周五交付。", metadata={"source":"demo.txt"})]
        chain = factory.return_value
        chain.invoke.side_effect = [AIMessage(content="周五。[片段1][片段9]"), AIMessage(content="周五。[片段1]")]
        self.assertEqual(answer_question(docs, "何时"), "周五。[片段1]")
        chain.invoke.side_effect = None
        chain.invoke.return_value = AIMessage(content="无法确定。")
        self.assertEqual(answer_question(docs, "何人"), "根据当前文档内容，无法确定。")
        chain.invoke.return_value = AIMessage(content="周五。")
        with self.assertRaisesRegex(ValueError, "引用"):
            answer_question(docs, "何时")

    # 先构造结构合法的待办，再给出已经取消的原文，验证任务渲染还会核对语义冲突。
    def test_cancelled(self):
        tasks = TaskList.model_validate({"decisions":[{"source":1,"kind":"当前待办","priority":"高"}]})
        with self.assertRaises(ValueError):
            render_tasks(tasks, ["升级计划已经取消。"])

    # 用可计数的向量库替身检验固定查询缓存。修改一次返回结果不应污染缓存，其他检索词每次仍访问底层。
    def test_policy(self):
        store = Mock()
        store.similarity_search.return_value = [{"source":"样本"}]
        idx = DemoPolicyIndex(store)
        fixed = "星湾采购金额审批规定"
        idx.similarity_search(fixed)[0].clear()
        self.assertEqual(idx.similarity_search(fixed)[0]["source"], "样本")
        for _ in range(2):
            idx.similarity_search("其他")
        self.assertEqual(store.similarity_search.call_count, 3)

    # 叠加的 patch 从靠近函数的一层开始注入参数。模拟摘要失败后点击本地重试，并确认页面再重跑不会第三次提交。
    @patch("urllib.request.urlopen", side_effect=OSError)
    @patch("src.graph.workflow.summarize_document")
    def test_fallback(self, summary, offline):
        library.save_upload("demo.txt", b"demo")
        summary.side_effect = [CloudError("401"), "本地成功"]
        page = AppTest.from_file("app.py", default_timeout=30).run()
        page.radio[0].set_value("文档总结").run()
        page.toggle[0].set_value(True).run()
        page.selectbox(key="cloud_provider").set_value("glm").run()
        page.checkbox(key="agree_glm").check().run()
        self.assertNotIn("demo-key", str(page.text_input))
        # 接收按钮文字，选择对应控件并触发一次 Streamlit 重跑，使后续断言读取新的页面状态。
        def click(label):
            next(b for b in page.button if b.label == label).click().run()
        click("生成文档总结")
        click("用本地模型重试")
        self.assertFalse(page.exception)
        self.assertFalse(page.toggle[0].value)
        self.assertEqual(page.markdown[-1].value, "本地成功")
        page.run()
        self.assertEqual(summary.call_count, 2)

    # 模拟助手查单后追问失败，验证手动切到本地时会使用当时的问题和单号，避免丢失指代关系。
    @patch("urllib.request.urlopen", side_effect=OSError)
    def test_assistant_retry(self, offline):
        from src.llm.selection import current_selection
        from src.agent.conversation import Turn
        from src.agent.loop import AgentResult
        providers = []

        # 接收问题和上轮单号，记录当前平台后按次数返回查单成功、云端失败、本地成功三种 Turn。
        def ask(question, previous, **options):
            providers.append(current_selection().provider)
            if len(providers) == 1:
                return Turn(question, "12800", order_id="PO-1001")
            self.assertEqual(previous, "PO-1001")
            self.assertEqual(question, "这笔订单谁审批？")
            if len(providers) == 2:
                return Turn(question, "401", result=AgentResult("401", 1, [], "model_error"))
            return Turn(question, "财务主管", order_id=previous)

        with patch("src.agent.panel.ask", side_effect=ask):
            page = AppTest.from_file("app.py", default_timeout=30).run()
            page.radio[0].set_value("智能助手").run()
            page.toggle[0].set_value(True).run()
            page.selectbox(key="cloud_provider").set_value("glm").run()
            page.checkbox(key="agree_glm").check().run()
            page.chat_input[0].set_value("查 PO-1001").run()
            page.chat_input[0].set_value("这笔订单谁审批？").run()
            next(b for b in page.button if b.label=="用本地模型重试").click().run()
            self.assertFalse(page.exception)
            self.assertEqual(providers, ["glm", "glm", "local"])
            self.assertEqual(page.info[-1].value, "财务主管")

    # 模拟连接测试先限流后成功，检查旧页面同时展示等待提示、额外重试次数和最终成功状态。
    @patch("urllib.request.urlopen", side_effect=OSError)
    def test_page_retry_notice(self, offline):
        self.post.side_effect = [httpx.Response(429), completion("连接正常")]
        page = AppTest.from_file("app.py", default_timeout=30).run()
        page.toggle[0].set_value(True).run()
        page.selectbox(key="cloud_provider").set_value("glm").run()
        page.checkbox(key="agree_glm").check().run()
        next(b for b in page.button if b.label=="测试连接").click().run()
        self.assertFalse(page.exception)
        self.assertTrue(any("12 秒后重试" in x.value for x in page.warning))
        self.assertTrue(any("额外网络重试 1 次" in x.value for x in page.caption))
        self.assertTrue(any("已返回正文" in x.value for x in page.success))
