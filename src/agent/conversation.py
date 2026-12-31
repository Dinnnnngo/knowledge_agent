# 智能助手的一轮对话入口，供 V3 的 ChatService 和早期 panel 调用。先看 ask 的本地短路，再看采购追问与文档分派。
# Turn 只表示一次交互。持久化和跨轮选取由上层负责，此处不把整段聊天记录发给模型。
"""网页对话的上下文边界。先读 ask，再读 loop.run_agent 和这里的 _confirmed_order。"""
import re
from copy import deepcopy
from src.llm.selection import measure
from dataclasses import dataclass
from uuid import uuid4
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from src.agent.loop import AgentResult, run_agent
from src.evaluation.dataset import DOCUMENTS
from src.rag.embeddings import get_embeddings
from src.service import policies


# 在 Chroma 外包一层窄接口，供助手的制度检索回调使用。先看固定查询缓存条件，再看一般问题如何走底层查询。
class DemoPolicyIndex:
    """只复用固定演示词的四条检索结果，任意输入、用户文档和模型回答都不缓存。"""
    # 接收已有的 Chroma 实例，给这个包装器保留一个固定查询的缓存槽。
    def __init__(self, store):
        self.store = store
        self._fixed = None

    # 根据查询和 k 返回候选文档。固定词命中缓存时复制嵌套元数据，避免调用方改写后续结果。
    def similarity_search(self, query, k=4):
        with measure("制度检索（含向量化）"):
            if query != "星湾采购金额审批规定" or k != 4:
                return self.store.similarity_search(query, k=k)
            if self._fixed is None:
                self._fixed = self.store.similarity_search(query, k=k)
            return deepcopy(self._fixed)


# V3 助手与早期面板共用此工厂，将演示语料向量化并返回内存索引包装器。独立制度查询另见 service.policies。
def policy_index():
    # Chroma 的内存客户端可能由同一进程共享。用新集合名隔离实例，不指定落盘目录。
    # 每份样本只有一个短片段，沿用评测的文件名，便于对照模型给出的引用。
    return DemoPolicyIndex(Chroma.from_documents(
        documents=[Document(page_content=text, metadata={"source": name})
                   for name, text in DOCUMENTS.items()],
        embedding=get_embeddings(),
        collection_name="policies_" + uuid4().hex,
    ))


# 带默认值的字段允许本地答复省略模型轨迹。order_id 的 str | None 表示单号可以暂时未知。
# action 只提供跳转建议。收到这条结果并不代表用户已经提交了审批。
@dataclass
class Turn:
    question: str
    answer: str
    order_id: str | None = None
    result: AgentResult | None = None
    model_label: str = ""
    channel: str = ""
    action: dict | None = None


_ORDER = re.compile(r"(?<![A-Z0-9-])PO-[0-9]{4}(?![A-Z0-9-])", re.I)
_REFERENCE = re.compile(r"[这那该此上]一?(?:[笔张个]?(?:采购单|订单|单)|笔(?=\s*(?:\d|的?(?:状态|金额|谁|怎么|呢)|[？?]|$)))")
_POLICY = re.compile(r"审批|批准|签批|制度|规定|规则|权限|条款|依据")
_SHORT = re.compile(r"^(?:那|那么|请问)?(?:金额|状态|审批人|谁(?:来|负责)?审批|由谁审批|多少钱|进度)(?:呢|是多少|是谁)?[？?。]*$")
_BAD_ID = re.compile(r"(?<![a-z])PO(?![a-z])|(?:单号|订单|采购单|单子)\s*[:：]?\s*\d", re.I)


# 从本轮轨迹中找与 requested 完全一致的成功记录，返回可供后续追问使用的编号，找不到则返回 None。
def _confirmed_order(result: AgentResult, requested: str | None) -> str | None:
    # 模型在自然语言中写出单号不算查单成功。只信本轮订单工具返回的结构化数据。
    for event in result.trace:
        data = event["result"]
        if event["name"] == "lookup_purchase_order" and "error" not in data and data.get("order_id") == requested:
            return requested
    return None


# 综合当前措辞和 previous 识别采购域与指代关系。两个布尔量由 ask 分别用于分流、决定能否补上旧单号。
def _purchase_scope(question: str, previous: str | None) -> tuple[bool, bool]:
    # 返回“是否进入演示域、是否关联已核实单号”。这里只隔离两个数据源，文档工具由模型选择。
    # “知识库里的 PO-1001”优先指向用户材料，而“按哪个制度文件审批”仍可追问订单。
    if re.search(r"知识库|上传|所选|选中|文档|资料|这份文件|文件中|文件里|[.](?:txt|pdf|md)(?![a-z0-9_])", question, re.I):
        return False, False
    follow = bool(_REFERENCE.search(question) or _SHORT.fullmatch(question))
    # “根据哪条规定”可继承单号；含新主体的“青禾项目最终审批人”不应被“审批”二字带回旧单。
    policy_follow = _POLICY.search(question) and re.match(
        r"^(?:那|那么|请问|请)?(?:根据|依据|按照|按|适用|由谁|谁|应该|需要|哪个|哪条|它|审批|批准|制度)", question
    )
    if previous and (policy_follow or re.search(r"它的?(?:状态|金额|进度)", question)):
        follow = True
    named = _ORDER.search(question) or _BAD_ID.search(question) or re.search(r"星湾|采购单|订单|查单|单号", question)
    return bool(named or follow), follow


# 结合前次单号和追问标记识别问候、办事引导及独立制度查询。命中返回 Turn，None 让 ask 继续处理。
def _local_turn(question, previous, follow_up):
    """无需生成的请求在选择模型工具前处理。页面跳转只提供建议，不执行写操作。"""
    short = re.sub(r"[\s，,。.!！?？~～]", "", question.lower())
    if re.fullmatch(r"(?:你好|您好|嗨|哈喽|hi|hello|hey|在吗|早上好|下午好|晚上好|早安|你好知库|知库你好)(?:呀|啊|吗)?"
                    r"|(?:你好|您好)?(?:请问)?(?:你是谁|你能.*什么|你会.*什么|你有什么功能|有什么功能|有什么用|功能介绍|帮助|help)", short):
        return Turn(question, "你好，我是知库助手。可以查企业制度、核对星湾采购单，也可以根据你上传的文档回答问题、总结、拆解任务和提取风险。"
                    "\n\n试试问「采购满一万元谁审批？」或「查询 PO-1001 的金额」。需要办理采购审批时，请到「办事大厅」确认。",
                    channel="使用帮助")
    if short in {"谢谢", "谢谢你", "多谢", "好的", "ok", "再见", "辛苦了"}:
        return Turn(question, "不客气，有需要随时来问我。", channel="智能助手")
    if re.fullmatch(r"(?:请|麻烦)?(?:你)?(?:帮我)?(?:处理|分析|查|查查|看看|帮忙|看)(?:一下|下|一下吧)?", short):
        return Turn(question, "你想查企业制度、查询采购单，还是处理自己的文档？请告诉我具体事项。", channel="需要补充")
    if re.search(r"上传|所选|选中|文档|资料|这份文件|文件[中里]|\.(?:md|txt|pdf)\b|(?<!企业)知识库", question, re.I):
        return None
    if re.search(r"(?:帮我|请|我要|发起|提交|直接|确认|代我).{0,12}(?:审批|通过|驳回|批准)|^(?:审批|批准|驳回|通过)一下", short) and not re.search(
            r"谁|如何|怎么|哪|规定|制度|多少|什么|是否|请问|查询|查一下|状态|进度|审批人|审批岗位", short):
        ids = _ORDER.findall(question.upper())
        key = ids[0] if len(ids) == 1 else previous if not ids and _REFERENCE.search(question) else None
        return Turn(question, "请在「办事大厅」核对采购单号和制度依据，手动发起或处理申请。当前没有提交任何操作。",
                    channel="办事大厅", action={"page": "办事大厅", "order": key})
    # 明确点名其他企业或给出新金额时，不把问题当成上一笔星湾订单的追问。
    standalone = re.search(r"云川|星湾|\d+\s*元|[一二三四五六七八九十\d]万", question)
    # 单独问制度可以在本地返回带出处的条款。关联具体订单时还需要查询金额，不能在这里提前回答。
    if not _ORDER.search(question) and not _BAD_ID.search(question) and (not follow_up or standalone):
        if policies.is_policy_query(question) or "企业知识库" in question:
            rows = policies.search(question)
            answer = "现有制度没有足够依据，无法确定。可在「企业知识库」查看已收录的条款。"
            if rows:
                answer = "以下为匹配的制度原文，未列出的情况无法确认。\n\n" + "\n\n".join(
                    f"- {r['text']}（{r['source']}）" for r in rows)
            return Turn(question, answer, channel="企业知识库", action={"page": "企业知识库"})
        if re.search(r"天气|明天会下雨|股票行情|剩余年假|年假余额|库存数量|打卡记录", question):
            return Turn(question, "当前未接入这项实时查询。若要查询上传的材料，请明确说“根据我的文档”并补充问题。", channel="使用帮助")


# 上层传入新问题、可选的历史单号和所选文件，得到一轮 Turn。**options 将检索器、进度回调等关键字参数转交给循环。
def ask(question: str, previous: str | None, *, selected: Path | None = None, **options) -> Turn:
    # 只传递最近一次成功核实的单号。显式新单优先，模糊或错误编号不可回退到旧单。
    question = question.strip()
    if not question or len(question) > 500:
        return Turn(question, "请输入 1 至 500 字的问题。")
    purchase, follow_up = _purchase_scope(question, previous)
    direct = _local_turn(question, previous, follow_up)
    if direct:
        return direct
    if not purchase:
        result = run_agent(question, document_mode=True, selected=selected, **options)
        answer = result.answer
        if result.reason == "no_tool_call":
            answer = "模型未选择文档工具，请明确要查询的事实或需要的分析。"
        return Turn(question, answer, result=result)

    # 先用集合合并重复单号，再从剩余文本检查残缺编号。通过唯一性检查后 next 才能安全取唯一值。
    ids = set(_ORDER.findall(question.upper()))
    remainder = _ORDER.sub("", question)
    # 代词旁边的裸数字可能是另一张单的编号。宁可让用户补全单号，也不把它绑定到上一张。
    ambiguous = not ids and (re.match(r"\d", question) or (follow_up and re.search(r"\d", question)))
    if len(ids) > 1 or _BAD_ID.search(remainder) or ambiguous:
        return Turn(question, "请一次提供一个有效的采购单号，格式为 PO- 加四位数字。")
    requested = next(iter(ids), None)
    prompt = question
    if not requested and follow_up:
        if not previous:
            return Turn(question, "还没有可关联的采购单，请提供单号，例如 PO-1001。")
        requested = previous
        # 只继承身份线索，主动重新查金额和状态，避免把历史回答里的旧值当作当前事实。
        prompt = f"请重新查询星湾采购单 {requested}，依据查询结果回答追问：{question}"
    needs_policy = bool(_POLICY.search(question))
    if not requested and re.search(r"查单|采购单|订单|单号", question) and (
        not needs_policy or re.search(r"查单|状态|进度|多少钱", question)
    ):
        return Turn(question, "查单请提供有效单号，例如 PO-1001。")
    if requested and needs_policy:
        prompt = (f"请查询星湾采购单 {requested} 的金额和状态，并检索星湾采购制度，"
                  f"根据适用条款回答以下问题，注明制度文件名。问题：{question}")
    result = run_agent(prompt, require_policy=needs_policy, requested_order=requested, **options)
    order = _confirmed_order(result, requested)
    answer = result.answer
    if result.reason == "final":
        # final 只说明模型写出了正文。按工具名检查最后一次结果，修正参数后成功的调用可以恢复。
        # 同名键后写覆盖先写。检查的是各工具最后一次返回，完整尝试过程仍保留在 trace。
        latest = {e["name"]: e["result"] for e in result.trace}
        failed = next((item for item in latest.values() if "error" in item), None)
        if failed:
            answer = failed["message"]
        elif requested and not order:
            answer = "未查询到该采购单的有效结果，请核对单号后重试。"
        elif needs_policy and not latest.get("search_policy", {}).get("passages"):
            answer = "未取得制度依据，无法确认适用条款。请重试。"
    elif result.reason == "no_tool_call":
        answer = "模型未调用工具，无法核实答案。查单请提供有效单号，例如 PO-1001。"
    return Turn(question, answer, order, result)
