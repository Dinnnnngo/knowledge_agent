# 从 agent.tools 或 service.business_chat 跟到 query_order，再看 query_mcp 如何通过标准输入输出与 server 通信。
# 一次查单启动一个子进程，结果以字典返回。这里的 RPC 请求编号只用于匹配协议响应，区别于模型的工具调用编号。
"""将同步 LangChain 工具接入 MCP。API 用独立工作线程执行 ask 并进入 use_procurement。"""
import asyncio
import os
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import sys

from src.procurement.orders import lookup

TOOL = "lookup_purchase_order"
_database = ContextVar("procurement_db", default=None)


# 服务用 with 给本次查单指定库路径。ContextVar 保存的是当前执行上下文的值，离开时用令牌恢复嵌套前的设置。
@contextmanager
def use_procurement(path: Path):
    """仅当前请求通过 MCP 读指定库。即使失败也必须恢复之前的上下文。"""
    token = _database.set(path.resolve())
    try:
        yield
    finally:
        _database.reset(token)


# 传入服务配置的库路径和业务单号。先启动子进程，再依次握手、发现和调用工具，最后返回校验过的业务结果。
async def query_mcp(path: Path, order_id: str) -> dict:
    """顺序发请求并校验响应 ID。客户端只接受一个约定的只读工具。"""
    # 子进程使用当前解释器和固定模块，无需 shell，也不继承当前用户的模型密钥。
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP") if key in os.environ}
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-X", "utf8", "-m", "src.procurement.server",
        "--database", str(path.resolve()), cwd=Path(__file__).resolve().parents[2],
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, env=env,
    )

    # 内部协程共用外层 process 管道。带编号的请求返回 result 字典，无编号的通知只发送。
    async def rpc(method, params, request_id=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            msg["id"] = request_id
        process.stdin.write(json.dumps(msg, ensure_ascii=False).encode("utf8") + b"\n")
        # drain 在写缓冲积压时让出事件循环。它只能说明可以继续写，真正的回复要从 stdout 按行读取。
        await process.stdin.drain()
        if request_id is None:
            return  # 单向通知，等待回复会死锁。
        reply = json.loads(await process.stdout.readline())
        if (reply.get("jsonrpc") != "2.0" or reply.get("id") != request_id
                or "error" in reply or not isinstance(reply.get("result"), dict)):
            raise ValueError("采购 MCP 响应不匹配")
        return reply["result"]

    try:
        # 这段握手与查单共享一次超时预算。进程创建在预算之前，退出等待另有时限。
        async with asyncio.timeout(15):
            info = await rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                             "clientInfo": {"name": "knowledge-agent", "version": "3.1"}}, 1)
            if info["protocolVersion"] != "2025-06-18" or "tools" not in info["capabilities"]:
                raise ValueError("不支持的 MCP 接口")
            await rpc("notifications/initialized", {})
            tools = (await rpc("tools/list", {}, 2))["tools"]
            item = next((t for t in tools if t["name"] == TOOL), None)
            if item is None or set(item["inputSchema"]["properties"]) != {"order_id"}:
                raise ValueError("采购工具接口不匹配")
            result = await rpc("tools/call", {"name": TOOL, "arguments": {"order_id": order_id}}, 3)
            # 先核对协议结果与业务错误标记是否一致，再验证金额、状态及单号。isError 为真也可能只是查无此单。
            data = result["structuredContent"]
            if not isinstance(data, dict) or result.get("isError", False) != ("error" in data):
                raise ValueError("采购工具响应不完整")
            return _validate(data, order_id)
    finally:
        # 关闭输入向服务端发出 EOF，等待它正常退出。超时则终止并再次等待，避免遗留子进程。
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            process.kill()
            await process.wait()


# 以原始单号核对返回字典，接受约定字段或已知业务错误。结构不符抛异常，由同步入口统一转换。
def _validate(data: dict, order_id: str) -> dict:
    # 动态发现并不代表信任所有工具。只接受约定的业务错误或同一编号的完整订单。
    if (set(data) == {"error", "message"} and isinstance(data["message"], str)
            and data["error"] in {"missing_order_id", "invalid_order_id", "not_found"}):
        return data
    if (set(data) == {"order_id", "amount_yuan", "status"} and data["order_id"] == order_id.strip().upper()
            and type(data["amount_yuan"]) is int and data["amount_yuan"] >= 0
            and isinstance(data["status"], str) and data["status"].strip()):
        return data
    raise ValueError("采购工具响应与请求不匹配")


# 同步工具传入订单号并直接取得结果。未绑定路径走旧演示内存库，绑定路径后只允许通过 MCP 查询。
def query_order(order_id: str):
    path = _database.get()
    if path is None:
        return lookup(None, order_id)
    try:
        # asyncio.run 创建并管理事件循环，调用线程会等到协程结束。V3 将同步业务放在线程执行，避免在 API 事件循环内嵌套运行。
        return asyncio.run(query_mcp(path, order_id))
    except TimeoutError:
        return {"error": "tool_timeout", "message": "采购 MCP 服务超时，请稍后重试。"}
    except Exception:
        # 不带出进程路径或堆栈，且绝不把演示内存库当作真实查询结果。
        return {"error": "mcp_unavailable", "message": "采购 MCP 服务不可用，请检查服务和依赖。"}
