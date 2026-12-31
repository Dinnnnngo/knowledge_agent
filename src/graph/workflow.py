# V3 由 agent/documents.py 的 execute_document 调用 build_workflow().invoke(state)。先读构图，再按 intent 跟进节点。
# 本模块负责分发和状态传递。文本来自 ingest 或 rag，生成和校验在 chains 完成。
# 这里的图处理文档四路任务。跨文档联合分析由 ChatService 单独调用，人工审批另有可恢复的图。
from typing import TypedDict, Literal, Optional, List

from langgraph.graph import StateGraph, START, END

from src.chains.summary import summarize_document
from src.chains.task_gen import generate_tasks
from src.chains.risk_extract import extract_risks
from src.chains.qa import answer_question
from src.chains.analysis_plan import full_text, plan, stage
from src.chains.long_document import summarize_parts, merge_tasks, merge_risks
from src.rag.library import search


# TypedDict 描述字典的键和值类型，类似给跨层消息写字段说明。运行时传递普通 dict，没有 C++ 结构体布局。
# Optional[str] 允许值为 None。键能否缺省是另一个问题，这里声明默认要求所有键，实际图调用只提供初始字段。
class WorkflowState(TypedDict):
    user_query: str # 用户的问题或指令
    intent: Optional[str] # 意图识别结果
    file_path: str # 用户上传/指定的文档路径
    document_content: str # 加载后的完整文档内容
    # 下行的向量库描述只涵盖一路召回。V3 还能融合关键词候选，列表顺序决定答案里的片段编号。
    retrieved_docs: Optional[list] # 从向量数据库检索到的相关文档片段
    result: Optional[str] # 最终处理结果

# 入口节点只返回 intent 的更新。LangGraph 将更新合入原状态，后续节点仍能读到 user_query 等字段。
def classify_intent(state: WorkflowState):
    # 界面已选模式时优先采用它。否则“项目有什么风险？”即使选了问答也可能误走单文档分析。
    if state.get("intent") in {"summary", "task", "risk", "qa"}:
        return {"intent": state["intent"]}
    query = state["user_query"].lower()

    # 无有效显式模式才用关键词兜底。any 按需读取生成器，首次命中即停，多类命中取先返回的分支。
    if any(keyword in query for keyword in ["总结", "概述", "摘要"]):
        return {"intent": "summary"}

    if any(keyword in query for keyword in ["任务", "拆解", "开发事项", "待办"]):
        return {"intent": "task"}

    if any(keyword in query for keyword in ["风险", "隐患", "问题点", "难点"]):
        return {"intent": "risk"}

    return {"intent": "qa"}

# 三个分析分支共享这一步。输入是所选文件路径，输出是供下一个节点使用的 document_content。
def load_document_content(state: WorkflowState):
    return {"document_content": full_text(state["file_path"])}


# 依据任务模式拆分全文，向进度回调报告预计调用数，返回正文列表或任务句列表的列表。
def _parts(content, mode):
    work = plan(content, mode)
    stage(f"正文 {len(content):,} 字符 · {len(work.parts)} 批 · 预计 {work.calls} 次分析请求（不含纠错）")
    return work.parts

# 全文能放入一批就直接总结，否则先写分段笔记再分层合并。三条分析链都通过 result 返回。
def run_summary(state: WorkflowState):
    text, query = state["document_content"], state.get("user_query", "")
    parts = _parts(text, "summary")
    result = summarize_document(text, query) if len(parts) == 1 else summarize_parts(parts, text, query)
    return {"result": result}

# 单批复用 generate_tasks，多批合并前先还原句子编号。合法的空待办也有可展示正文。
def run_task_gen(state: WorkflowState):
    text = state["document_content"]
    batches = _parts(text, "task")
    result = generate_tasks(text) if len(batches) == 1 else merge_tasks(batches)
    return {"result": result}

# 单批沿用风险链的文本格式；多批先核验 JSON 中的引文，再合并同名风险。
def run_risk_extract(state: WorkflowState):
    text = state["document_content"]
    parts = _parts(text, "risk")
    result = extract_risks(text) if len(parts) == 1 else merge_risks(parts)
    return {"result": result}

# 问答节点直接检索活动库。返回答案和原始候选两项，界面还要用相同顺序映射引用编号。
def run_qa(state: WorkflowState):
    # 文件范围由 ChatService 在请求上下文中绑定，search 自行读取；不使用单篇分析的 file_path。
    retrieved_docs = search(state["user_query"])

    # 这里依赖 answer_question 默认返回字符串。打开可选返回开关会改变 result 的类型。
    result = answer_question(retrieved_docs, state["user_query"])
    return {
        "retrieved_docs": retrieved_docs,
        "result": result,
    }

# 条件边回调只读 intent 并返回路由标签。Literal 提示允许的字符串，具体跳转由调用它的边映射决定。
def route_by_intent(state: WorkflowState) -> Literal["run_summary", "run_task_gen", "run_risk_extract", "run_qa"]:
    intent = state["intent"]

    if intent == "summary":
        return "run_summary"
    if intent == "task":
        return "run_task_gen"
    if intent == "risk":
        return "run_risk_extract"
    return "run_qa"

# 构图函数返回可执行的编译图。可类比注册消息处理器，真正的调用由 invoke 和图的边驱动。
def build_workflow():
    graph = StateGraph(WorkflowState)

    # 第二个参数传入函数对象，没有括号。若此处直接调用函数，此时还没有请求状态。
    graph.add_node("load_document_content", load_document_content)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("run_summary", run_summary)
    graph.add_node("run_task_gen", run_task_gen)
    graph.add_node("run_risk_extract", run_risk_extract)
    graph.add_node("run_qa", run_qa)

    graph.add_edge(START, "classify_intent")
    # 先看下方从 classify_intent 出发的边。这里注册的是加载成功后的第二次分发。
    # 字典推导将三个标签映射到同名节点。QA 不经过此处，所以映射里没有 run_qa。
    graph.add_conditional_edges("load_document_content", route_by_intent,
                                {name: name for name in ("run_summary", "run_task_gen", "run_risk_extract")})

    # 第一次分发把三种分析标签都映射到加载节点，保留 intent 供第二次分发。只有 QA 直接到业务节点。
    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "run_summary": "load_document_content",
            "run_task_gen": "load_document_content",
            "run_risk_extract": "load_document_content",
            "run_qa": "run_qa",
        },
    )

    # END 终止本次图执行，仍向 invoke 的调用方返回合并状态。V3 的会话记录由 ChatService 交给 store 保存。
    graph.add_edge("run_summary", END)
    graph.add_edge("run_task_gen", END)
    graph.add_edge("run_risk_extract", END)
    graph.add_edge("run_qa", END)

    return graph.compile()
