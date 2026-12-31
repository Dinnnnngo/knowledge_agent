# 先读 APITest 的进程内 FastAPI 测试，再读 Interop 用 SDK 启动真实 MCP 子进程的部分。前者不占用监听端口。
"""只使用虚构数据、回环 HTTP 和临时 SQLite。"""
import base64
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from src.service.api import Backend, fastapi_app
from src.rag import library


class APITest(unittest.TestCase):
    # unittest 每个用例前都创建独立后端。enterContext 把临时目录、补丁和客户端的退出动作登记给测试框架。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", root / "library"))
        self.backend = Backend(root / "test.sqlite")
        self.client = self.enterContext(TestClient(fastapi_app(self.backend)))
        self.client.headers.update({"X-KA-Client":"workspace"})

    # 同一字节流换名上传应复用 ID。Base64 负责把二进制装进 JSON，路径越界和索引失效另作检查。
    def test_upload(self):
        body = dict(name="demo.md", content=base64.b64encode(b"abc").decode())
        first = self.client.post("/api/documents", json=body).json()
        self.assertIn("id", first)
        self.assertEqual(self.client.post("/api/documents",json=dict(body,name="other.md")).json(), first)
        self.assertEqual(self.client.post("/api/documents",json=dict(body,name="../outside.md")).status_code,400)
        (library.ROOT / "active.json").write_text("{")
        res = self.client.get("/api/documents").json()
        self.assertTrue(res["index"]["invalid"])
        self.assertEqual(len(res["files"]),1)

    # 分别触发来源限制、请求字段校验和云端未授权，确认拒绝发生在调用助手及创建会话之前。
    def test_boundaries(self):
        c = self.client
        self.assertEqual(c.get("/api/history",headers={"Origin":"https://example.invalid"}).status_code,403)
        self.assertEqual(c.post("/api/chat",json={"thread_id":"a","question":"hello","file_path":"bad"}).status_code,422)
        with patch("src.service.chat.ask") as ask:
            res = c.post("/api/chat",json={"thread_id":"a","question":"hello","provider":"qwen4"})
            self.assertEqual(res.status_code,400)
            ask.assert_not_called()
        self.assertEqual(c.get("/api/sessions").json(), [])

    # 以缺单号的问题走本地提示分支，核对 SSE 结果、会话隔离和指标脱敏。读完整响应无法证明逐帧到达时间。
    def test_stream(self):
        c = self.client
        res = c.post("/api/chat/stream",json={"thread_id":"abc","question":"这笔订单谁审批？"})
        self.assertEqual(res.status_code,200)
        self.assertIn("text/event-stream",res.headers["content-type"])
        self.assertIn("event: result",res.text)
        history=c.post("/api/history",json={"thread_id":"abc"}).json()
        self.assertEqual(history[0]["reason"],"guard")
        self.assertEqual(c.post("/api/history",json={"thread_id":"b"}).json(),[])
        stats=c.get("/api/metrics").json()
        self.assertEqual(stats["stats"]["count"],1)
        self.assertNotIn("这笔订单",str(stats))

    # 用可控的文档执行器上报进度，检查结果帧里没有把 Python 回调当作数据序列化。
    def test_progress(self):
        from src.llm.selection import current_selection
        # 按实际调用约定接收位置参数，模拟一次进度通知并返回后端所需的文档回答字典。
        def fake(*args):
            current_selection().usage.on_chat_model_start({}, [])
            return dict(answer="已核对", intent="summary", source="demo", passages=[])
        with patch("src.service.chat.execute_document", side_effect=fake):
            r = self.client.post("/api/chat/stream", json={"thread_id":"abc","question":"总结","mode":"summary"})
        self.assertIn("模型请求 1",r.text)
        self.assertIn("event: result",r.text)
        self.assertNotIn("on_progress", r.text)

    # 小额单应分给部门经理。同一请求再次提交拒绝决定必须报错，避免重复生效。
    def test_small_order(self):
        body = {"thread_id":"abc", "order_id":"PO-1003"}
        r = self.client.post("/api/approvals/start", json=body).json()
        self.assertEqual(r["approver"],"部门经理")
        dec = dict(thread_id="abc",request_id=r["request_id"],approve=False)
        self.assertEqual(self.client.post("/api/approvals/decide",json=dec).json()["status"],"rejected")
        self.assertEqual(self.client.post("/api/approvals/decide",json=dec).status_code,400)


class Interop(unittest.IsolatedAsyncioTestCase):
    # 每个异步测试拥有独立事件循环。由 SDK 完成握手、发现和查单，对比成功对象与未知单号错误。
    async def test_sdk(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        with TemporaryDirectory() as tmp:
            params = StdioServerParameters(command=sys.executable, args=["-B","-m","src.procurement.server",
                                          "--database", str(Path(tmp) / "db.sqlite")])
            # *streams 把读写流拆成位置参数。async with 退出时先关闭会话，再回收底层传输。
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                listing = await client.list_tools()
                self.assertEqual([t.name for t in listing.tools], ["lookup_purchase_order"])
                tool = listing.tools[0].name
                good = await client.call_tool(tool, {"order_id":"PO-1001"})
                self.assertEqual(good.structuredContent["amount_yuan"],12800)
                bad = await client.call_tool(tool, {"order_id":"PO-9999"})
                self.assertTrue(bad.isError)
                self.assertEqual(json.loads(bad.content[0].text)["error"],"not_found")
