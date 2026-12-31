# 接口层把 workspace.py 发来的 JSON 转成受约束的参数，交给聊天、文件、审批等服务。
# 先读 Backend.routes 找一个 URL，再顺着 fastapi_app.register → execute 跟到业务函数。
# 对话进度另走 stream → events，最终仍执行 ChatService.run。HTTP 连接和业务会话有不同的寿命。
"""本机单用户 API。FastAPI 与兼容入口共用请求模型、业务代码和 SSE 事件。"""
import asyncio
import base64
import json
import re
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.llm.credentials import configured_key
from src.chains.analysis_plan import AnalysisLimit, preview
from src.chains import multi_analysis
from src.rag import library
from src.service.chat import Chat, ChatMode, ChatService, THREAD, DocumentId, selected_paths
from src.service.monitor import dashboard
from src.state import approval
from src.procurement.orders import lookup
from src.service import file_manager, policies

# JSON 中 Base64 比原始文件大，外层请求大小和解码后的文件大小分别检查。
LIMIT = 15 * 1024 * 1024


# Request 是业务参数的基类。strict 要求类型匹配，extra 禁止附带未定义字段。
# Python 注解本身不会拦截坏值，这里的运行时校验由 Pydantic 的 BaseModel 实现。
class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


# Thread 表示一次业务会话的定位参数。它不创建 Python 线程，也不携带聊天正文。
class Thread(Request):
    thread_id: str = Field(pattern=THREAD)


# mode 可省略，也能显式传 null。工作台传入当前模式，旧调用方省略时会查同会话的混合记录。
class History(Thread):
    mode: ChatMode | None = None


# 查询某个模块的会话列表只需模式，选中具体会话后才用 History 获取消息。
class SessionList(Request):
    mode: ChatMode


# 发起审批只接受规定格式的单号。金额与审批人由服务端查询和计算，不能由界面指定。
class Apply(Thread):
    order_id: str = Field(pattern=r"^PO-[0-9]{4}$")


# 继承会带上 thread_id。手填 actor 用于演示审计，不能证明调用者的身份。
class Operator(Thread):
    actor: str = Field(default="演示审批人", min_length=1, max_length=40, pattern=r"^[^\r\n]+$")


# order_id 标识订单，request_id 则精确指向用户看到的那轮审批。单号相同也可能已开始新一轮。
class ResetOrder(Operator):
    order_id: str = Field(pattern=r"^PO-[0-9]{4}$")
    request_id: str = Field(min_length=1, max_length=80)
    confirm: bool


# 继承会话与操作人字段，再用申请号定位等待中的决定。approve=False 明确表示驳回。
class Decide(Operator):
    request_id: str = Field(min_length=1, max_length=80)
    approve: bool


# 文件名与 Base64 文本一同放进 JSON。这一层只管字段长度，解码和文件内容检查还在后面。
class Upload(Request):
    name: str = Field(min_length=1, max_length=160)
    content: str = Field(min_length=1, max_length=LIMIT)


# 单篇分析预算依赖文档及所选提供方。Literal 限定可用名字，不能据此推断模型已连通。
class PlanRequest(Request):
    document_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    provider: Literal["local", "qwen4", "glm"]


# 列表保留选择顺序。这里检查数量和 ID 格式，selected_paths 还要检查重复项和当前可用性。
class MultiPlan(Request):
    document_ids: list[DocumentId] = Field(min_length=2, max_length=4)
    provider: Literal["local", "qwen4", "glm"]


# kind 约定预览对象，ge=1 把零页和负页拦在进入文件管理逻辑之前。
class PreviewFile(Request):
    document_id: DocumentId
    kind: Literal["text", "chunks"]
    page: int = Field(default=1, ge=1)


# 目标状态和操作确认是两个独立布尔值。恢复时 archived 为假，confirm 仍须为真。
class ArchiveFile(Request):
    document_id: DocumentId
    archived: bool
    confirm: bool


# 查单、审计和预览可重置的申请共用此输入。这里只限制长度，具体编号校验留给各处理函数。
class OrderQuery(Request):
    order_id: str = Field(max_length=40)


# 手动制度检索可留空问题或不限企业。注意它和 agent/tools.py 中给模型使用的同名参数类字段不同。
class PolicyQuery(Request):
    question: str = Field(default="", max_length=500)
    company: Literal["", "星湾", "云川"] = ""


# 把可公开的业务错误和未知异常分开，调用者只能收到接口层选定的消息。
class Problem(Exception):
    """只向调用方暴露本地定义的错误，不返回带路径或请求体的堆栈。"""


# 服务启动时只创建一个 Backend；多个请求共享会话服务和文件操作锁，各次推理状态单独创建。
class Backend:
    # path 指向业务 SQLite 文件，文档根目录由 server.main 单独设置。
    def __init__(self, path):
        self.path = Path(path)
        self.chat = ChatService(self.path)
        self.building = threading.Lock()

    # 返回侧栏所需的文件列表和索引快照。清单损坏时用 invalid 标记，仍允许用户查看原件。
    def documents(self):
        try:
            info = library.active()
            if not isinstance(info, dict) or not isinstance(info.get("files", []), list):
                raise ValueError
        except (ValueError, OSError):
            info = {"invalid": True}
        files = [{"id": p.parent.name, "name": p.name} for p in library.uploads()]
        if info.get("files"):
            # 集合用于快速判断 ID 是否可见。下面的 ** 展开旧字典，后写的 files 替换同名键。
            # 只改响应副本，chunks 仍代表整个快照，磁盘上的 active.json 不被改写。
            active_ids = {f["id"] for f in files}
            info = {**info, "files": [i for i in info["files"] if i in active_ids]}
        return {"files": files, "index": info}

    # 处理移除和恢复请求，返回文件 ID 与新状态。竞争时立即提示，finally 保证异常也会释放锁。
    def archive(self, body: ArchiveFile):
        # 同一服务中，禁止在构建快照或保存新文件的过程中切换可用状态。
        if not self.building.acquire(blocking=False):
            raise Problem("正在更新文档或索引，请稍后重试。")
        try:
            return file_manager.set_archived(body.document_id, body.archived, body.confirm)
        finally:
            self.building.release()

    # 根据文件顺序和模型预算返回多文档分析计划。这里只估算，发送时还要重新核对文件。
    def multi_plan(self, body: MultiPlan):
        paths = selected_paths(body.document_ids)
        try:
            return multi_analysis.plan(paths, body.provider)
        except AnalysisLimit as exc:
            # from None 隐去异常链的显示。只有已知可公开的限制信息才原样交给界面。
            raise Problem(str(exc)) from None
        except Exception:
            raise Problem("无法解析所有文档，请逐份预览并核对内容。") from None

    # 由侧栏请求单篇分析计划。生成器逐个比对上传 ID，next 的第二个参数是无匹配时的默认值。
    def document_plan(self, body: PlanRequest):
        selected = next((p for p in library.uploads() if p.parent.name == body.document_id), None)
        if not selected or not selected.resolve().is_relative_to((library.ROOT / "uploads").resolve()):
            raise Problem("所选文档不存在，请刷新页面。")
        try:
            return preview(selected, body.provider)
        except (ValueError, RuntimeError, OSError):
            raise Problem("无法读取正文，请检查文件与编码。") from None

    # 接收文件名与 Base64 文本，返回实际保存的文件名和摘要 ID。重复内容可能沿用早先的文件名。
    def upload(self, body: Upload):
        # 文件标识取内容摘要。限制 Windows 特殊名称与路径，调用者不能指定目录。
        from pathlib import PureWindowsPath
        if (re.search(r'[\\/:*?"<>|\x00-\x1f]', body.name)
                or PureWindowsPath(body.name).stem.upper().split(".")[0] in
                {"CON", "NUL", "PRN", "AUX", *(f"{s}{i}" for s in ("LPT", "COM") for i in range(1,10))}):
            raise Problem("请使用普通文件名，不含目录和特殊字符。")
        try:
            # validate=True 防止非法编码字符被忽略。通过解码后仍需由文档加载器检查内容。
            data = base64.b64decode(body.content, validate=True)
            if len(data) > 10 * 1024 * 1024:
                raise Problem("单份文件上限为 10 MiB。")
            if not self.building.acquire(blocking=False):
                raise Problem("正在更新文档或索引，请稍后重试。")
            try:
                path = library.save_upload(body.name, data)
            finally:
                self.building.release()
            return {"name": path.name, "id": path.parent.name}
        # 先捕获专门的子类，避免下方较宽的错误分支把“已移除”误报为格式错误。
        except library.ArchivedError as exc:
            raise Problem(str(exc)) from None
        except (ValueError, RuntimeError, OSError):
            raise Problem("请检查文件格式和正文，支持文本 PDF、UTF-8 TXT、Markdown。") from None

    # 建库按钮对所有可用原件发起一次重建，成功后读取活动清单返回。不会在普通问答中触发。
    def build(self):
        if not self.building.acquire(blocking=False):
            raise Problem("已有建库任务，请等待完成。")
        try:
            paths = library.uploads()
            if not paths:
                raise Problem("请先上传文档。")
            library.rebuild(paths)
            return library.active()
        except Problem:
            raise
        except Exception:
            raise Problem("建库失败，请检查 Ollama、向量模型和文件。原活动版本保留。") from None
        # 无论 return 还是 raise 都会经过 finally，职责近似 C++ 作用域守卫，释放逻辑需显式写出。
        finally:
            self.building.release()

    # 快速查询把单号交给只读仓库，再将对应金额的制度条款合并到订单卡片。
    def order(self, body: OrderQuery):
        # 直接查询和 MCP 复用同一个参数化 SQL 入口，查询不会启动审批工作流。
        row = lookup(self.path, body.order_id)
        if "error" in row:
            raise Problem(row["message"])
        return {**row, **approval.policy_for(row["amount_yuan"])}

    # 为 FastAPI 和兼容服务提供注册表。无请求模型的条目走 GET，有模型的条目走 POST。
    def routes(self):
        # 三元组定义请求路径、请求类型与同步处理器，两个传输入口共享同一份定义。
        return [
            # lambda 延迟到请求到达才执行。这里列出可配置的模型，未实际发起推理来测试可用性。
            ("/api/health", None, lambda: {"ok": True, "models": [
                k for k in ("qwen4", "glm", "local") if k == "local" or configured_key(k)]}),
            ("/api/documents", None, self.documents),
            ("/api/documents/catalog", None, file_manager.catalog),
            ("/api/documents/preview", PreviewFile, lambda r: file_manager.preview(r.document_id, r.kind, r.page)),
            ("/api/documents/archive", ArchiveFile, self.archive),
            ("/api/documents/multi-plan", MultiPlan, self.multi_plan),
            ("/api/orders/lookup", OrderQuery, self.order),
            ("/api/policies", None, policies.catalog),
            ("/api/policies/search", PolicyQuery, lambda r: policies.search(r.question.strip(), r.company)),
            ("/api/documents", Upload, self.upload),
            ("/api/documents/plan", PlanRequest, self.document_plan),
            ("/api/knowledge/build", Request, lambda _: self.build()),
            ("/api/sessions", None, self.chat.store.sessions),
            ("/api/sessions/list", SessionList, lambda r: self.chat.store.mode_sessions(r.mode)),
            ("/api/history", History, lambda r: self.chat.store.history(r.thread_id, r.mode)),
            # 普通聊天忽略进度事件，星号形参接收任意数量的位置参数。流式入口则会转发它们。
            ("/api/chat", Chat, lambda r: self.chat.run(r, lambda *_: None)),
            ("/api/approvals", Thread, lambda r: approval.list_requests(self.path, r.thread_id)),
            ("/api/approvals/start", Apply, lambda r: approval.start(self.path, r.thread_id, r.order_id)),
            ("/api/approvals/decide", Decide, lambda r: approval.decide(
                self.path, r.thread_id, r.request_id, r.approve, r.actor)),
            ("/api/approvals/audit", OrderQuery, lambda r: approval.audit(self.path, r.order_id)),
            ("/api/approvals/reset-candidate", OrderQuery, lambda r: approval.reset_candidate(self.path, r.order_id)),
            ("/api/approvals/reset", ResetOrder, lambda r: approval.reset_demo(
                self.path, r.thread_id, r.order_id, r.confirm, r.actor, expected_request=r.request_id)),
            ("/api/metrics", None, lambda: dashboard(self.path)),
        ]


# 将异常映射为能展示的提示。不能直接把底层异常全文下发，里面可能含路径、输入或连接信息。
def safe_error(exc):
    if isinstance(exc, (Problem, file_manager.FileManagerError)):
        return str(exc)
    if isinstance(exc, ValidationError):
        return "请求字段不符合接口要求。"
    if isinstance(exc, ValueError) and str(exc).startswith((
            "请输入操作人", "请确认重置", "仅支持重置", "请先处理", "该订单", "请提供有效的采购单号",
            "本会话", "请先配置", "所选文件", "未找到采购单", "仅待审批", "此订单", "此申请", "订单已变更")):
        return str(exc)
    return "服务未能完成请求，请检查本机依赖与服务状态。"


# 调用同步处理器，返回业务结果与 HTTP 状态码组成的二元组。签名中的 *args 收集参数，调用时再展开。
async def execute(fn, *args):
    # 同步推理与 SQLite 移出事件循环，等待模型时健康检查仍可返回。
    try:
        # await 只暂停当前协程；to_thread 在工作线程执行 fn。写成 fn(*args) 再传入会提前阻塞事件循环。
        return await asyncio.to_thread(fn, *args), 200
    except Exception as exc:
        return {"detail": safe_error(exc)}, 400 if isinstance(exc, (Problem, ValueError)) else 500


# 每轮的阶段通知可以提前到达。最终正文由 result 事件一次交付，逐字展示在 UI 层完成。
# 每次流式请求创建一个异步生成器。生产者执行一轮聊天，消费者按到达顺序 yield 字节帧。
async def events(service, request):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    # emit 是同步业务线程的回调，闭包持有本次请求的 loop 与 queue。
    # 类似 C++ 向事件线程投递消息，传递的是待执行函数与参数。后台线程不能直接操作 asyncio.Queue。
    def emit(kind, payload):
        loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

    # 将 run 的最终返回值也送入同一队列，避免最后一个工具进度和正文由两条路径争用连接。
    async def produce():
        data, status = await execute(service.run, request, emit)
        await queue.put(("result" if status == 200 else "error", data))

    # create_task 立即安排生产者运行。若此时直接 await produce()，只能在整轮完成后才开始取进度。
    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                # 10 秒仅限制本次等队列的时间。超时后继续等，冒号开头的 SSE 注释帧用于保活。
                kind, data = await asyncio.wait_for(queue.get(), 10)
            except TimeoutError:
                yield b": heartbeat\n\n"
                continue
            # 每条 SSE 事件以空行分隔。JSON 编码会转义正文里的换行，前端按 event 和 data 两行解包。
            yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
            if kind in ("result", "error"):
                return
    finally:
        # 客户端关闭后不再转发，已进入工作线程的同步调用仍可能完成并落库。
        if not task.done():
            task.cancel()


# 根据来源和工作台请求头做本机防误用检查，返回布尔值。该标识无法代替登录认证。
def allowed(headers):
    # 本地单用户演示，不开放跨源浏览器访问。UI 通过服务端 httpx 请求。
    return not headers.get("Origin") and headers.get("X-KA-Client") == "workspace"


# server.main 传入共享 Backend，返回配置完成的 ASGI 应用，交由 Uvicorn 运行。
def fastapi_app(backend):
    from fastapi import FastAPI, Request as HTTPRequest
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, StreamingResponse
    app = FastAPI(title="Knowledge Agent V3", version="3.0")

    # 装饰器在构建应用时登记拦截器。每次请求先检查来源和长度，合格后才调用下一层。
    @app.middleware("http")
    async def guard(request: HTTPRequest, call_next):
        if request.url.path.startswith("/api/") and not allowed(request.headers):
            return JSONResponse({"detail": "请使用本机工作台。"}, status_code=403)
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdigit() or int(size) > LIMIT:
                return JSONResponse({"detail": "请求过大或未指定长度。"}, status_code=413)
        return await call_next(request)

    # 统一处理框架解析请求时的失败，避免把带原始输入的校验详情回传。下划线代表未用的请求对象。
    @app.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        return JSONResponse({"detail": "请求字段不符合接口要求。"}, status_code=422)

    # register 每次调用建立独立闭包，固定本路由的 fn。若直接在外层循环定义 endpoint，可能都捕获最后一项。
    def register(url, schema, fn):
        if schema:
            # body 的类型来自注册时的 schema，FastAPI 据此读取、验证 JSON，并把模型实例传给函数。
            async def endpoint(body: schema):
                value, status = await execute(fn, body)
                return JSONResponse(value, status_code=status)
        else:
            # 无请求体的入口不声明 body，返回值仍通过同一个 execute 转成 HTTP 响应。
            async def endpoint():
                value, status = await execute(fn)
                return JSONResponse(value, status_code=status)
        app.add_api_route(url, endpoint, methods=["POST" if schema else "GET"], name=url.split("/")[-1])

    # *spec 把三元组拆成三个位置参数。这里注册函数对象，启动时不执行查询或写入。
    for spec in backend.routes():
        register(*spec)

    # 聊天流单独使用 StreamingResponse 逐帧转发。头部发出后的业务错误通过 error 事件表示。
    @app.post("/api/chat/stream")
    async def stream(body: Chat):
        return StreamingResponse(events(backend.chat, body), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return app
