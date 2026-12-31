# unittest 在进程内通过 FastAPI 串联文档管理、跨文档聊天与审批，先看客户端准备，再按各测试中的请求顺序追踪。
"""覆盖收尾模块之间的 HTTP 边界。所有写操作仅使用临时目录。"""
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from src.rag import library
from src.service.api import Backend, fastapi_app
from src.ui.document_center import markdown_report


class FinishAPI(TestCase):
    # 每例为 Backend 注入临时数据库并替换文档根目录。TestClient 仍经过路由校验与工作台请求头检查。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root / "docs"))
        self.c = self.enterContext(TestClient(fastapi_app(Backend(root/"orders.db"))))
        self.c.headers["X-KA-Client"] = "workspace"

    # 将关键字参数收为 data 字典，提交到相对路由。先比较预期状态码，再返回解析后的 JSON 供业务断言。
    def post(self, url, expected=200, **data):
        response = self.c.post("/api/" + url, json=data)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    # 对照移除前后的预览、可用列表和管理目录，验证必须明确确认，且同内容换名不能绕过移除。
    def test_visibility_and_confirmation(self):
        key = library.save_upload("试点.md", "秘密预算".encode()).parent.name
        archive = dict(document_id=key, archived=True)
        self.post("documents/archive", 400, **archive, confirm=False)
        self.assertEqual(self.post("documents/preview", document_id=key, kind="text")["items"][0]["text"], "秘密预算")
        self.post("documents/archive", **archive, confirm=True)
        self.assertFalse(self.c.get("/api/documents").json()["files"])
        self.assertTrue(self.c.get("/api/documents/catalog").json()[0]["archived"])
        # 400 表示已移除的业务限制，下一条 422 表示路径格式连请求模型校验都未通过。
        self.post("documents/preview", 400, document_id=key, kind="chunks")
        self.post("documents/preview", 422, document_id="../hidden", kind="text")
        msg = self.post("documents", 400, name="另名.txt", content=base64.b64encode("秘密预算".encode()).decode())
        self.assertIn("恢复", msg["detail"])
        self.post("documents/archive", document_id=key, archived=False, confirm=True)
        self.assertEqual(len(library.uploads()), 1)

    # 装饰器把替身注入 analyze 参数，保留真实请求校验、文件选择、结果入库与 Markdown 导出。
    @patch("src.service.chat.multi_analysis.analyze")
    def test_multi_and_export(self, analyze):
        ids = [library.save_upload("同名.md", s.encode()).parent.name for s in ["乙", "甲"]]
        data = dict(mode="joint", thread_id="case", question="联合总结 日期")
        self.post("chat", 422, **data, document_ids=ids[:1])
        self.post("chat", 422, **data, document_ids=[ids[0]]*2)
        # 未同意云端发送时必须提前失败，不应进入分析函数。
        self.post("chat", 400, **data, document_ids=ids, provider="qwen4", consent=False)
        plan = self.post("documents/multi-plan", document_ids=ids, provider="local")
        self.assertEqual((plan["parts"], plan["calls"]), (2, 1))
        analyze.return_value = dict(intent="joint", answer="摘要[片段1] [片段2]", passages=[
            dict(source="A", page=3, text="乙", cited=True), dict(source="B", text="甲", cited=True),
            dict(source="A", text="未用内容", cited=False)])
        result = self.post("chat", **data, document_ids=ids)
        # 从调用记录解包实参，核对跨层传递后仍按选择顺序读取同名文档，且只传剥离操作名后的重点。
        paths, mode, focus = analyze.call_args.args
        self.assertEqual(([p.parent.name for p in paths], mode, focus), (ids, "joint", "日期"))
        self.assertEqual(result["scope"], ids)
        report = markdown_report(result)
        self.assertIn("第 3 页", report)
        self.assertNotIn("未用内容", report)
        self.post("documents/archive", document_id=ids[1], confirm=True, archived=True)
        self.post("chat", 400, **data, document_ids=ids)
        # 合法请求只有一次。次数断言也能发现被拦截的请求意外进入分析环节。
        analyze.assert_called_once()

    # 走完驳回、确认重置、重新申请和通过，核对审计顺序、两份申请记录与源订单状态。
    def test_approval_audit_and_replay(self):
        target = dict(order_id="PO-1003")
        args = dict(thread_id="case", **target)
        draft = self.post("approvals/start", **args)
        decision = dict(thread_id="case", request_id=draft["request_id"], approve=False)
        self.post("approvals/decide", 400, **decision, actor="   ")
        self.post("approvals/decide", **decision, actor="林安")
        reset = self.post("approvals/reset-candidate", **target)
        self.assertEqual(reset["request_id"], draft["request_id"])
        self.post("approvals/reset", 400, **args, **reset, confirm=False)
        self.assertEqual(self.post("orders/lookup", **target)["status"], "已驳回")
        self.post("approvals/reset", **args, **reset, confirm=True)
        events = self.post("approvals/audit", **target)
        self.assertEqual(events[1]["actor"], "林安")
        self.assertEqual(events[0]["action"], "reset")
        second = self.post("approvals/start", **args)["request_id"]
        self.assertNotEqual(draft["request_id"], second)
        self.post("approvals/decide", thread_id="case", request_id=second, approve=True)
        # 故意重用上一轮 reset 字典里的旧申请号。即便订单号相同，也不能回滚已经通过的新申请。
        self.post("approvals/reset", 400, **args, **reset, confirm=True)
        self.assertEqual(self.post("orders/lookup", **target)["status"], "已通过")
        self.assertEqual(len(self.post("approvals", thread_id="case")), 2)
