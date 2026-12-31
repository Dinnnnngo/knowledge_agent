# V3 一轮对话的调度中心。FastAPI 交给工作线程执行，工具、文档链和会话库都在本层汇合。
# 阅读顺序建议从 Chat 的字段约束到 run，再看 _turn 的记忆读取、分支选择和统一落库。
"""将 V2 的同步 Agent 和四条链封装为可从后台线程执行的一轮请求。"""
import threading
import httpx
import sqlite3
from dataclasses import asdict
from functools import lru_cache
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.agent.conversation import ask, policy_index
from src.agent.documents import execute_document, document_error
from src.chains import multi_analysis
from src.llm.cloud import CloudError
from src.llm.credentials import configured_key
from src.llm.selection import Selection, use_model
from src.procurement.client import use_procurement
from src.rag import library
from src.state.store import Store
from src.service import business_chat, monitor, policy_chat
from src.service import dialogue

THREAD = r"^[a-zA-Z0-9_-]{1,64}$"
# Literal 枚举合法字符串。Annotated 让 Pydantic 在 str 的基础上额外核验文档 ID 格式。
ChatMode = Literal["agent", "qa", "summary", "task", "risk", "policy", "business", "joint", "compare"]
MULTI = {"joint": "联合总结", "compare": "文档对比"}
DocumentId = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


# 将前端传来的有序 ID 映射成可读路径列表。客户端不能直接指定服务器上的任意路径。
def selected_paths(ids):
    """预估与执行都从当前可用文件重新解析 ID，严格保持用户给定的顺序。"""
    files = {p.parent.name: p for p in library.uploads() if p.is_file()}
    if len(set(ids)) != len(ids) or not 2 <= len(ids) <= 4 or any(i not in files for i in ids):
        raise ValueError("所选文件不可用，请选择 2 至 4 份不同的有效文档。")
    return [files[i] for i in ids]


# 请求体先做单字段检查，再做跨字段检查。未知字段会报错，避免字段拼错后静默使用默认值。
class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    thread_id: str = Field(pattern=THREAD)
    question: str = Field(min_length=1, max_length=500)
    mode: ChatMode = "agent"
    company: Literal["", "星湾", "云川"] = ""
    # str | None 表示允许字符串或空值。默认值 None 还允许请求省略这个字段。
    order_id: str | None = Field(default=None, pattern=r"^PO-[0-9]{4}$")
    document_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    # 问答范围与用于全文分析的单个文件独立。空列表表示整个活动索引。
    # 工厂在每次构造实例时提供列表，避免多轮请求共享同一个可变默认对象。
    document_ids: list[DocumentId] = Field(default_factory=list)
    provider: Literal["local", "qwen4", "glm"] = "local"
    consent: bool = False

    # 字段解析后由 Pydantic 自动调用。通过时返回当前实例，冲突时抛错，阻止错误上下文进入工具。
    @model_validator(mode="after")
    def check_context(self):
        if (self.order_id and self.mode != "business") or (self.company and self.mode != "policy"):
            raise ValueError("上下文不属于当前模块。")
        if self.mode in ("policy", "business") and (self.document_id or self.document_ids):
            raise ValueError("此模块不能访问个人文档。")
        if self.mode in MULTI and (self.document_id or not 2 <= len(self.document_ids) <= 4 or
                                   len(self.document_ids) != len(set(self.document_ids)) or
                                   len(self.question.removeprefix(MULTI[self.mode]).strip()) > 450):
            raise ValueError("请选择 2 至 4 份不同文档，关注重点限 450 字。")
        return self


# 综合助手首次需要制度向量检索时才构建索引，后续调用复用当前进程缓存的对象。
@lru_cache(maxsize=1)
def _policy():
    return policy_index()


# 把问题转成候选段落列表，作为回调传给 ask，让助手无需知道如何初始化制度索引。
def _search(q):
    return _policy().similarity_search(q, k=4)


# 从工具结果提取 QA 段落给前端，其他任务默认返回空列表。跨文档分析另有来源处理。
def source_list(item):
    # 不把订单制度工具的候选段落伪装成文档链已引用的证据。
    if item.get("intent") == "qa":
        return item.get("passages", [])
    return []


# 每个后端实例持有一个调度服务。请求级数据留在方法内部，跨请求的消息由 Store 按会话读取。
class ChatService:
    # 按服务传入的数据库路径创建会话仓库。活动会话集合仅在此服务实例内共享。
    def __init__(self, path):
        self.path = path
        self.store = Store(path)
        self._active = set()
        self._lock = threading.Lock()

    # 接收校验后的请求与事件回调，返回完整一轮结果。相同会话重复提交直接报错。
    def run(self, req, emit):
        # 锁仅保护检查与登记这一步及后面的清理。_active 里的会话号在整个推理期间保留，防止同一实例重复受理。
        with self._lock:
            if req.thread_id in self._active:
                raise ValueError("本会话尚有请求执行中。")
            self._active.add(req.thread_id)
        try:
            return self._turn(req, emit)
        # finally 在返回和抛错两条路径都会执行，防止一次失败让这个会话永久处于忙碌状态。
        finally:
            with self._lock:
                self._active.discard(req.thread_id)

    # 同步完成一次请求。emit 负责中途通知，返回字典供接口发最终结果并供后续轮次读取。
    def _turn(self, req, emit):
        start = perf_counter()
        trace_id = uuid4().hex
        # lambda 捕获本轮 emit，只有适配器通知重试或阶段变化时才执行，构造 Selection 时不会发送。
        choice = Selection(req.provider, configured_key(req.provider), req.consent,
                           on_retry=lambda msg: emit("retry", {"message": msg}),
                           on_stage=lambda msg: emit("stage", {"message": msg}))
        if not choice.ready:
            raise ValueError("请先配置模型密钥，并明确同意本次发送。")
        # 回调只发送次数，不将正在生成的未验证正文和隐私字段泄露给前端。
        choice.usage.on_progress = lambda count: emit("stage", {"message": f"模型请求 {count} · 等待返回"})
        # 会话号和模式共同决定读取范围。综合入口另用 kind 区分上一轮讨论的是订单、制度还是文档。
        history = self.store.history(req.thread_id, req.mode)
        # [-1] 取最后一项，空历史要先回退。只取结构化状态，避免把整段对话原样塞进提示词。
        last = history[-1] if history else {}
        prior = last.get("memory") or {}
        kind, state = prior.get("kind"), prior.get("state", {})
        previous = state.get("order_id") if kind == "business" else last.get("order_id")
        # 生成器按需遍历可用文件，next 的第二个参数是查无匹配时的默认值。
        selected = next((p for p in library.uploads() if p.parent.name == req.document_id), None) if req.document_id else None
        if req.document_id and not selected:
            raise ValueError("所选文件不存在，请重新选择。")
        tools = []
        evidence = []
        actual_file = None

        # 内部回调接收一次工具执行事件，同时累积证据、耗时与实际文件，向界面推送简报。
        def report(event):
            # 类似 C++ lambda 按引用修改外层变量。Python 给外层名字重新赋值需 nonlocal，列表 append 则不用。
            nonlocal actual_file
            result = event["result"]
            if result.get("intent") in ("summary", "task", "risk"):
                actual_file = result.get("source")
            if event["name"] in ("lookup_purchase_order", "search_policy"):
                evidence.append({"name": event["name"], "args": event.get("args", {}),
                                 "result": result})
            summary = dict(name=event["name"], step=event["step"], elapsed=round(event["elapsed_s"], 4),
                           status=result.get("error", "ok"), origin=event.get("origin", "model"))
            tools.append(summary)
            emit("tool", summary)

        emit("start", {"trace_id": trace_id, "model": choice.label, "mode": req.mode})
        order = None
        sources = []
        channel = ""
        action = None
        memory = {}
        agent = req.mode == "agent"
        # 只有综合入口需要推断追问类型。专属入口直接按 mode 处理，分支先后决定冲突时谁优先。
        policy_follow = agent and kind == "policy" and policy_chat.continues(req.question, state)
        order_follow = agent and previous and dialogue.order_followup(req.question)
        doc_follow = agent and kind == "qa" and dialogue.doc_followup(req.question)
        # with 限定本轮的模型、采购数据源与检索范围，离开代码块时恢复原上下文，包括异常退出。
        with use_model(choice), use_procurement(self.path), library.use_scope(req.document_ids):
            if req.mode in MULTI:
                paths = selected_paths(req.document_ids)
                actual_file = "、".join(f"{p.name} · {p.parent.name[:6]}" for p in paths)
                emit("stage", {"message": f"正在分析 {len(paths)} 份文档，核对原文与来源"})
                before = perf_counter()
                try:
                    # 去掉界面添加的操作名，剩余内容才是关注重点。跨文档处理直接分析选定文件。
                    focus = req.question.removeprefix(MULTI[req.mode]).strip()
                    item = multi_analysis.analyze(paths, req.mode, focus)
                    if not item.get("answer", "").strip():
                        raise ValueError("模型未返回正文。")
                # 不同异常映射成可展示的错误结果，让后面的工具记录与成功路径使用同一套结构。
                except CloudError as exc:
                    item = {"error": "cloud_error", "message": str(exc)}
                except (TimeoutError, httpx.TimeoutException):
                    item = {"error": "tool_timeout", "message": "文档分析超时，请缩小范围或稍后重试。"}
                except (ConnectionError, httpx.TransportError):
                    item = {"error": "tool_unavailable", "message": "无法连接模型服务，请检查后重试。"}
                except ValueError as exc:
                    item = document_error(exc)
                    if str(exc).startswith("输出校验失败"):
                        item["message"] = "跨文档分析未通过引用或内容校验，请减少材料或明确关注重点后重试。"
                except Exception as exc:
                    item = document_error(exc)
                report(dict(name=req.mode, result=item, origin="manual", step=1, elapsed_s=perf_counter()-before))
                answer = item.get("answer") or item.get("message")
                reason = item.get("error", "final")
                sources = item.get("passages", [])
            # 业务与制度追问各自产生新的 memory。channel 是展示标签，不能替代请求 mode 做历史隔离。
            elif req.mode == "business" or order_follow:
                emit("stage", {"message": "核对采购单与适用制度"})
                item = business_chat.respond(req.question, state, req.order_id, report)
                answer, order, reason = item["answer"], item["order_id"], item["reason"]
                memory = dict(kind="business", state=item["memory"])
                channel = "业务查询"
            elif req.mode == "policy" or policy_follow:
                channel = "企业知识库"
                emit("stage", {"message": "按企业与主题核对制度原文"})
                before = perf_counter()
                decision = policy_chat.resolve(req.question, state, req.company)
                memory = dict(kind="policy", state=decision["memory"])
                if agent:
                    # 综合入口沿用本地制度速查；专属问答区才调用模型归纳并校验引用。
                    action = {"page": channel}
                    answer = decision["message"] or "\n\n".join(
                        f"- {r['text']}（{r['source']}）" for r in decision["rows"])
                    reason = "guard" if decision["message"] else "final"
                else:
                    report(dict(name="policy_lookup", step=1, origin="application",
                                result={}, elapsed_s=perf_counter()-before))
                    item = dialogue.policy_answer(decision)
                    answer = item.get("answer") or item.get("message")
                    reason = item.get("error", "final")
                    sources = source_list(item)
            elif agent and not doc_follow:
                emit("stage", {"message": "正在判断意图并选择工具"})
                # 传入的是函数对象。ask 可以走本地规则，也可以进入 Agent Loop 并分步回调 report。
                turn = ask(req.question, previous, selected=selected, policy_search=_search, on_event=report)
                answer, order, res = turn.answer, turn.order_id, turn.result
                channel, action = turn.channel, turn.action
                reason = res.reason if res else "guard"
                if channel and not res:
                    reason = "final"
                if channel == "企业知识库":
                    memory = dict(kind="policy", state=policy_chat.resolve(req.question, {})["memory"])
                elif order:
                    memory = dict(kind="business", state={"order_id": order})
                elif channel in ("智能助手", "使用帮助"):
                    memory = prior
                # 仅从末次工具结果提取 QA 来源。若最终答案被拦截或执行有误，不能把本轮统计为正常完成。
                if res and res.trace:
                    sources = source_list(res.trace[-1]["result"])
                    if res.trace[-1]["result"].get("intent") == "qa":
                        memory = dict(kind="qa", state=dialogue.document_question(req, {})[1])
                    if reason == "final" and (answer != res.answer or
                                              any(t["status"] != "ok" for t in tools)):
                        reason = "guard"
            else:
                # 固定操作和已判定的文档追问直接调用工具，避免模型再次选择任务。
                qa = req.mode == "qa" or doc_follow
                name = "knowledge_qa" if qa else {"summary": "summarize_document",
                        "task": "generate_tasks", "risk": "extract_risks"}[req.mode]
                emit("stage", {"message": "正在检索知识库" if qa else "正在分析所选文档"})
                before = perf_counter()
                query = req.question
                if qa:
                    # 解包得到改写后的检索问题与下一轮状态。保存的原始提问仍取自 req.question。
                    query, context = dialogue.document_question(req, state)
                item = execute_document(name, {}, query, selected)
                if qa and not item.get("error"):
                    memory = dict(kind="qa", state=context)
                report(dict(name=name, result=item, origin="application" if agent else "manual",
                            step=1, elapsed_s=perf_counter()-before))
                answer = item.get("answer") or item.get("message")
                reason = item.get("error", "final")
                sources = source_list(item)
        # 移除临时进度回调，随后用实际调用次数决定展示所选模型还是本地处理。
        del choice.usage.on_progress
        if not channel:
            if evidence:
                names = {e["name"] for e in evidence}
                channel = "业务查询 · 企业制度" if len(names) > 1 else (
                    "企业知识库" if "search_policy" in names else "业务查询")
            elif tools:
                channel = "我的文档"
        # scope 记录实际使用的文档范围，区别于全文分析的单个文件名和工具返回的证据。
        scope = req.document_ids if req.mode in MULTI or any(t["name"] == "knowledge_qa" for t in tools) else []
        result = dict(trace_id=trace_id, thread_id=req.thread_id, question=req.question,
                      channel=channel, action=action, scope=scope, mode=req.mode, memory=memory,
                      model=choice.label if choice.usage.calls else "本地处理", answer=answer, order_id=order, tools=tools,
                      usage=asdict(choice.usage), elapsed=round(perf_counter()-start, 3),
                      reason=reason, sources=sources, document=actual_file, evidence=evidence)
        # 先保存可恢复的完整对话，再尝试写统计。两次写入有不同的失败策略。
        self.store.append(req.thread_id, result)
        try:
            monitor.record(self.path, result)
        except sqlite3.Error:
            # 会话已保存，不能因为统计失败而诱导重新调用付费模型。
            emit("warning", {"message": "回答已保存，本次统计未写入。"})
        return result
