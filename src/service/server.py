# launch.py 把本模块作为独立后端进程启动。先读 main 了解目录与端口，再看 api.Backend.routes。
# 日常路径由 FastAPI 处理请求；兼容路径使用下面的 aio_app，二者共享业务函数与返回格式。
"""仅绑定本机端口。缺 FastAPI 时用已有 aiohttp 启动同一份路由，明确标注实际运行引擎。"""
import argparse
from importlib.util import find_spec
from pathlib import Path

from src.service.api import Backend, Chat, LIMIT, allowed, events, execute, fastapi_app
from src.rag import library


# 用已初始化的 Backend 构造 aiohttp 应用。局部导入让正常 FastAPI 路径无需先加载兼容框架。
def aio_app(backend):
    from aiohttp import web

    # 装饰器标记中间件。guard 收到请求和后续处理函数，来源不合格时在路由执行前抛出 403。
    @web.middleware
    async def guard(request, handler):
        if not allowed(request.headers):
            raise web.HTTPForbidden()
        return await handler(request)

    app = web.Application(client_max_size=LIMIT, middlewares=[guard])

    # 对每个 URL 注册一个捕获 schema、fn 的异步入口，避免把传输框架的请求对象传入业务层。
    def register(url, schema, fn):
        # endpoint 手动完成 FastAPI 通常代劳的参数校验，解析失败返回 422，成功则等待业务结果。
        async def endpoint(request):
            try:
                # await 取到原始请求体后，由 Pydantic 校验并构造实例。无请求体的函数对应空实参列表。
                args = [schema.model_validate_json(await request.read())] if schema else []
            except ValueError:
                return web.json_response({"detail": "请求字段不符合接口要求。"}, status=422)
            value, status = await execute(fn, *args)
            return web.json_response(value, status=status)
        app.router.add_route("POST" if schema else "GET", url, endpoint)

    # 与 FastAPI 注册表相同。星号解包的顺序必须与 register 的三个参数一致。
    for spec in backend.routes():
        register(*spec)

    # 先验证 Chat 再开启流，避免错误参数已经收到成功的 HTTP 响应头。
    async def stream(request):
        try:
            body = Chat.model_validate_json(await request.read())
        except ValueError:
            return web.json_response({"detail": "请求字段不符合接口要求。"}, status=422)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8",
                                               "Cache-Control": "no-cache"})
        await response.prepare(request)
        # async for 等待异步生成器的下一帧；await write 让发送速度受连接写入能力约束。
        async for frame in events(backend.chat, body):
            await response.write(frame)
        return response

    app.router.add_post("/api/chat/stream", stream)
    return app


# 解析启动参数，配置文档库与业务库并开启服务。调用持续到服务退出，业务请求由框架分发。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--compat", action="store_true")
    args = parser.parse_args()
    # 测试显式传入临时数据目录，同时隔离上传原件、向量库、会话和审批记录。
    library.ROOT = args.data.resolve() / "chroma_db_app"
    backend = Backend(args.data.resolve() / "workspace.sqlite3")
    # find_spec 检查包能否找到，不能验证所有依赖都可加载。--compat 可主动走兼容路径。
    if find_spec("fastapi") and not args.compat:
        import uvicorn
        print("FastAPI / Uvicorn", flush=True)
        uvicorn.run(fastapi_app(backend), host="127.0.0.1", port=args.port, access_log=False)
    else:
        from aiohttp import web
        print("aiohttp 兼容模式（未使用 FastAPI）", flush=True)
        web.run_app(aio_app(backend), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
