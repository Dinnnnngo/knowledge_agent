# unittest 异常回归。按引用编号、日期重试、页面超时的顺序读。
# 最后一例用 AppTest 驱动旧版 app.py，在回环地址模拟 Ollama 的响应。V3 的 SSE 事件另见 test_v3_api.py。
import httpx
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from langchain_core.messages import AIMessage

from streamlit.testing.v1 import AppTest
from src.chains.document_output import invoke_document_chain
from src.chains.qa import cited_indices
from src.llm.model import get_chat_model
from src.rag import library


class TestResultRecovery(unittest.TestCase):
    # 给出 3 个候选，只接受范围内的引用。集合相等不代表答案语义已核实。
    def test_citation_bounds(self):
        self.assertEqual(cited_indices("候选 [片段0] [片段9]，引文 [片段2]。", 3), {2})
        self.assertEqual(cited_indices("无法确定。", 3), set())

    # 给 invoke_document_chain 注入模拟响应，覆盖纠正成功和连续两次错误。
    def test_weekday_correction(self):
        chain = Mock()
        source = "测试组在下周三提交报告。"
        # 每次调用消费一个消息。首条添加了“前”，第二条保留原文。
        chain.invoke.side_effect = [AIMessage(content="下周三前提交。"), AIMessage(content=source)]
        self.assertEqual(invoke_document_chain(chain, source), source)
        # call_args 记录最近一次调用，args[0] 是传给 invoke 的输入字典。
        self.assertIn("下周三前", chain.invoke.call_args.args[0]["correction"])
        self.assertIn("只有：下周三。", chain.invoke.call_args.args[0]["correction"])
        chain.invoke.side_effect = None
        chain.invoke.return_value = AIMessage(content="本周三提交。")
        with self.assertRaisesRegex(ValueError, "星期"):
            invoke_document_chain(chain, source)

    # 同一页面会话依次成功、超时、恢复。重点核对失败时旧结果仍可见。
    def test_timeout_and_retry(self):
        class Handler(BaseHTTPRequestHandler):
            # HTTP 框架按方法名分派 POST。延迟超过测试客户端的读取上限即可触发超时。
            def do_POST(self):
                if self.server.delay:
                    time.sleep(0.5)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"model":"local","message":{"role":"assistant","content":"OK"},"done":true}\n')

            # 覆盖请求处理器的日志钩子，忽略框架传入的格式串和参数，避免访问日志干扰断言输出。
            def log_message(self, *args):
                pass

        # 端口 0 让系统分配空闲端口。后台线程处理请求，避免阻塞同进程的测试客户端。
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.delay = False
        threading.Thread(target=server.serve_forever, daemon=True).start()
        # 清理函数后注册先执行，先停止服务循环，再关闭监听套接字。
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with TemporaryDirectory() as folder, patch.object(library, "ROOT", Path(folder)):
            library.save_upload("a.txt", b"Demo")
            with patch("src.llm.model.OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}"):
                model = get_chat_model()
            self.assertEqual(model.client_kwargs["timeout"].read, 120)
            self.assertEqual(model.client_kwargs["timeout"].connect, 5)
            # 仅缩短这个实例的等待时间。这里访问依赖库的内部属性，升级库时需重新核对。
            model._client._client.timeout = httpx.Timeout(0.15)
            # 替换总结模块实际查找的名字，保证页面里的模型工厂也返回本地测试客户端。
            with patch("src.chains.summary.get_chat_model", return_value=model):
                app = AppTest.from_file("app.py").run(timeout=60)
                app.toggle[0].set_value(False).run()
                app.radio[0].set_value("文档总结").run()
                # lambda 延迟查找按钮，next 从当前控件中取首个匹配项，避免保留上一轮页面的引用。
                button = lambda: next(b for b in app.button if b.label == "生成文档总结")
                button().click().run()
                self.assertEqual(app.markdown[-1].value, "OK")
                server.delay = True
                button().click().run()
                self.assertIn("超时", app.error[0].value)
                self.assertEqual(app.markdown[-1].value, "OK")
                server.delay = False
                button().click().run()
                self.assertFalse(app.error)
                self.assertEqual(app.markdown[-1].value, "OK")
