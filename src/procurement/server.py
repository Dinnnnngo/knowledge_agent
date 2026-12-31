# 由 client.query_mcp 拉起。沿 main 的按行收发、Session.handle 的状态机读到 orders.lookup。调试输出混进 stdout 会破坏协议。
"""独立采购服务，只实现 MCP 2025-06-18 的 stdio 工具子集。stdout 专用于 JSON-RPC。"""
import argparse
import json
from pathlib import Path
import sys
import sqlite3

from src.procurement.orders import initialize, lookup

VERSION = "2025-06-18"
# readOnlyHint 向客户端描述意图。实际限制来自只开放固定方法、校验参数和订单仓库的只读连接。
TOOL = {
    "name": "lookup_purchase_order", "description": "按采购单号（PO-加四位数字）查询金额（元）与状态。",
    "annotations": {"readOnlyHint": True},
    "inputSchema": {
        "type": "object", "properties": {"order_id": {"type": "string"}},
        "additionalProperties": False,
    },
}


# 把握手进度和数据库位置放在同一实例，handle 处理下一条消息时仍能检查前置步骤。
class Session:
    """一个 stdio 子进程对应一个会话。客户端只见单号参数，不可传数据库路径或 SQL。"""
    # 启动时使用命令行提供的库路径准备演示表，并把本进程的握手状态初始化为 new。
    def __init__(self, path: Path):
        initialize(path)
        self.path = path
        self.state = "new"

    # 接收一条已解析的 JSON 消息，按协议状态分派。请求返回应答字典，合法通知返回 None，主循环据此决定是否写回。
    def handle(self, msg) -> dict | None:
        # 闭包在被调用时读取 req_id，把错误码与说明封装为协议错误。非法编号会先置空再构造回复。
        def error(code, message):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

        req_id = msg.get("id") if isinstance(msg, dict) else None
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0"
                or not isinstance(msg.get("method"), str)):
            return error(-32600, "Invalid request")
        method = msg["method"]
        if "id" not in msg:
            # 通知不回复。只有收到 initialized 才开始接受工具调用。
            if method == "notifications/initialized" and self.state == "negotiating":
                self.state = "ready"
            return None
        if type(req_id) not in (int, str):
            req_id = None
            return error(-32600, "Invalid id")
        params = msg.get("params", {})
        if not isinstance(params, dict):
            return error(-32602, "Invalid params")
        if method == "ping":
            result = {}
        elif method == "initialize" and self.state == "new":
            if not (isinstance(params.get("protocolVersion"), str)
                    and isinstance(params.get("capabilities"), dict)
                    and isinstance(params.get("clientInfo"), dict)):
                return error(-32602, "Invalid initialization")
            # 协商后还要等客户端发 initialized 通知。仅收到 initialize 请求并不表示可以开始调工具。
            self.state = "negotiating"
            result = {"protocolVersion": VERSION, "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "starbay-procurement", "version": "1.0"}}
        elif self.state != "ready":
            return error(-32002, "Client not initialized")
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call":
            if params.get("name") != TOOL["name"]:
                return error(-32602, "Unknown tool")
            args = params.get("arguments", {})
            # 字典转集合只保留键，取差集即可发现越界参数。允许缺号以便下游给出业务提示。
            if (not isinstance(args, dict) or set(args) - {"order_id"}
                    or not isinstance(args.get("order_id", ""), str)):
                return error(-32602, "Invalid tool arguments")
            try:
                data = lookup(self.path, args.get("order_id", ""))
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                return error(-32603, "Order database unavailable")
            # 业务错误（如查无此单）是可展示的结构化结果，和 JSON-RPC 协议错误分开处理。
            result = {"structuredContent": data, "isError": "error" in data,
                      "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]}
        else:
            return error(-32601, "Method not found")
        return {"jsonrpc": "2.0", "id": req_id, "result": result}


# 从进程参数建立会话，循环读取 UTF-8 消息直至输入关闭。每条应答都主动刷新，否则等待下一行的双方可能互相阻塞。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    service = Session(parser.parse_args().database)
    for line in sys.stdin.buffer:
        try:
            reply = service.handle(json.loads(line.decode("utf-8")))
        except (ValueError, RecursionError):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if reply is not None:
            sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n")
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
