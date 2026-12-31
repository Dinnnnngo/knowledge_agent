# 先读数据库夹具与 lookup，再读 stdio 调用和 ask，最后对照协议处理器的输入边界。
"""只在临时目录中写假订单。模型回复仅用于驱动循环，MCP 进程和 SQL 都真实执行。"""
import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from src.agent.conversation import ask
from src.agent.tools import lookup_purchase_order
from src.procurement.client import query_mcp, query_order, use_procurement
from src.procurement.orders import initialize, lookup
from src.procurement.server import Session
from test_agent_loop import call, scripted


class ProcurementTest(unittest.TestCase):
    # 每例准备独立的 SQLite 文件，额外插入一笔默认样例没有的订单来追踪数据来源。
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "中文 测试" / "orders.db"
        initialize(self.path)
        # 此记录只存在于当前测试的磁盘库，能识别误读内存示例或其他请求的情况。
        # closing 负责关闭连接，内层 db 上下文负责事务提交或异常回滚，两者职责不同。
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO purchase_orders VALUES ('PO-3030', 1060, '到货中')")

    # 重用库文件核对新增行、编号规范化和已有样例，防止初始化覆盖业务数据。
    def test_persistence(self):
        initialize(self.path)
        self.assertEqual(lookup(self.path, " po-3030 "), {
            "order_id": "PO-3030", "amount_yuan": 1060, "status": "到货中"})
        self.assertEqual(lookup(self.path, "PO-1002")["status"], "已完成")

    # 通过工具入口逐项验证缺参、格式错误和查无此单。subTest 让失败记录带上对应输入。
    def test_stdio_errors(self):
        with use_procurement(self.path):
            for key, code in [("", "missing_order_id"), ("PO-99", "invalid_order_id"),
                              ("PO-9999", "not_found")]:
                with self.subTest(key=key):
                    self.assertEqual(lookup_purchase_order.invoke({"order_id": key})["error"], code)

    # 预排两轮 AIMessage，先请求查单再作答。检查工具结果既进入轨迹也回到下一轮消息。
    def test_agent_and_mcp(self):
        fake = scripted(AIMessage(content="", tool_calls=[call(order_id="PO-3030")]),
                        AIMessage(content="采购单 PO-3030 到货中。"))
        with use_procurement(self.path):
            turn = ask("查一下 PO-3030 的状态", None, model=fake)
        self.assertEqual(turn.order_id, "PO-3030")
        self.assertEqual(turn.result.trace[0]["result"]["amount_yuan"], 1060)
        self.assertIn("到货中", fake.history[1][-1].content)
        # 离开 use_procurement 后再查临时单号，应看不到刚才的记录。
        self.assertEqual(query_order("PO-3030")["error"], "not_found")

    # 同时查两份库里的同一单号，若共享了错误的数据库路径，两个结果就无法区分。
    def test_distinct_databases(self):
        # 把两项异步查询交给 gather，返回值顺序对应传入顺序，与实际完成先后无关。
        async def concurrent():
            return await asyncio.gather(
                query_mcp(self.path, "PO-3030"),
                query_mcp(self.path.with_name("second.db"), "PO-3030"),
            )
        a, b = asyncio.run(concurrent())
        self.assertEqual((a["status"], b["error"]), ("到货中", "not_found"))

    # 注入超时和进程错误。真实工具失败时应报告原因，不能拿默认样例冒充本次查询结果。
    def test_no_implicit_fallback(self):
        with use_procurement(self.path):
            for exc, code in [(TimeoutError(), "tool_timeout"), (OSError("private-path"), "mcp_unavailable")]:
                with patch("src.procurement.client.query_mcp", side_effect=exc):
                    result = query_order("PO-1001")
                self.assertEqual(result["error"], code)
                self.assertNotIn("private-path", str(result))
        self.assertEqual(query_order("PO-1001")["amount_yuan"], 12800)

    # 绕开传输层直接喂给协议处理器，依次检查握手、只读工具清单、参数校验和未知方法。
    def test_protocol(self):
        service = Session(self.path)
        # 把方法名和关键字参数封装成单个 JSON-RPC 请求，返回原始响应便于检查协议错误码。
        def send(method, **params):
            return service.handle({"jsonrpc":"2.0", "id":1, "method":method, "params":params})
        self.assertIn("error", send("tools/list"))
        result = send("initialize", protocolVersion="2025-06-18", capabilities={},
                      clientInfo={"name":"test", "version":"1.0"})
        self.assertIn("tools", result["result"]["capabilities"])
        self.assertIsNone(service.handle({"jsonrpc":"2.0","method":"notifications/initialized"}))
        tools = send("tools/list")["result"]["tools"]
        self.assertEqual([tool["name"] for tool in tools], ["lookup_purchase_order"])
        self.assertEqual(list(tools[0]["inputSchema"]["properties"]), ["order_id"])
        self.assertTrue(tools[0]["annotations"]["readOnlyHint"])
        for name, args in [("approve", {}), ("lookup_purchase_order", {"path":"user.db"}),
                           ("lookup_purchase_order", {"order_id": 1001})]:
            self.assertEqual(send("tools/call", name=name, arguments=args)["error"]["code"], -32602)
        self.assertEqual(send("orders/delete")["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
