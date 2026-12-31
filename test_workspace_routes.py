# 先看测试如何预选私人文件，再比较助手快捷回答、独立查询和指定文档范围三条路径。
"""六模块的数据边界。回环 API 配临时库，不接触真实会话或模型。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.service.api import Backend, fastapi_app
from src.rag import library
from src.state.approval import policy_for


class Workspaces(TestCase):
    # 建立隔离的 API 和上传样例，给后续路由测试制造一个容易误用的已选文档。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root/"uploads"))
        self.client = self.enterContext(TestClient(fastapi_app(Backend(root/"test.sqlite"))))
        self.client.headers["X-KA-Client"] = "workspace"
        doc = library.save_upload("demo.txt", b"private")
        self.data = dict(thread_id="test", document_id=doc.parent.name)

    # 将选工具入口设为被调用就失败。简单意图应直接返回提示或跳转信息，不能擅自分析文件或发起审批。
    def test_assistant_shortcuts(self):
        with patch("src.agent.conversation.run_agent", side_effect=AssertionError("不应选工具")):
            for prompt, expected in [
                ("你好", "知库助手"), ("你能做什么？", "办事大厅"),
                ("帮我处理一下", "具体事项"), ("今天的天气怎么样？", "未接入"),
                ("采购金额满一万元，谁来审批？", "星湾采购审批.txt"),
                ("云川退货单由谁复核？", "售后主管"), ("帮我发起 PO-1003 的审批申请", "没有提交"),
            ]:
                result = self.client.post("/api/chat", json=dict(self.data, question=prompt)).raise_for_status().json()
                self.assertIn(expected, result["answer"])
                self.assertEqual(result["tools"], [])
                self.assertIsNone(result["document"])
                self.assertEqual(result["usage"]["calls"], 0)
        self.assertEqual(result["action"]["order"], "PO-1003")
        self.assertEqual(self.client.post("/api/approvals",json={"thread_id":"test"}).json(), [])
        self.assertEqual(self.client.post("/api/history",json={"thread_id":"test","mode":"qa"}).json(), [])

    # 分别用制度范围和单号查询，检查金额分界及错误输入，并验证纯手动查询不创建对话记录。
    def test_independent_queries(self):
        c = self.client
        self.assertEqual(len(c.get("/api/policies").json()), 12)
        result = c.post("/api/policies/search", json={"question":"满一万元采购谁审批", "company":"云川"})
        self.assertEqual([r["source"] for r in result.json()], ["云川采购审批.txt"])
        self.assertEqual(policy_for(10000)["approver"],"财务主管")
        self.assertEqual(policy_for(9999)["approver"],"部门经理")
        for bad in ("", "../x", "PO-0", "PO-9999"):
            self.assertEqual(c.post("/api/orders/lookup", json={"order_id": bad}).status_code, 400)
        row = c.post("/api/orders/lookup", json={"order_id":" po-1003 "}).json()
        self.assertEqual((row["order_id"],row["amount_yuan"],row["approver"]),("PO-1003",6200,"部门经理"))
        self.assertFalse(c.get("/api/sessions").json())
        self.assertFalse(c.get("/api/metrics").json()["runs"])

    # 区分格式不合规的请求和合法格式但不存在的文档。后者不能悄悄退回全库检索。
    def test_unknown_scope(self):
        body = dict(self.data,question="培训预算",mode="qa",document_ids=["bad"])
        self.assertEqual(self.client.post("/api/chat",json=body).status_code,422)
        body["document_ids"]=["a"*64]
        result = self.client.post("/api/chat",json=body).json()
        self.assertEqual(result["reason"],"invalid_scope")
        self.assertFalse(result["sources"])
