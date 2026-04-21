from typing import TypedDict, Literal, Optional, List

from langgraph.graph import StateGraph, START, END

from src.chains.summary import summarize_document
from src.chains.task_gen import generate_tasks
from src.chains.risk_extract import extract_risks
from src.chains.qa import answer_question
from src.ingest.loader import load_document
from src.rag.splitter import split_documents
from src.rag.vectorstore import build_vectorstore
from src.rag.retriever import get_retriever


class WorkflowState(TypedDict):
    user_query: str # 用户的问题或指令
    intent: Optional[str] # 意图识别结果
    file_path: str # 用户上传/指定的文档路径
    document_content: str # 加载后的完整文档内容
    retrieved_docs: Optional[list] # 从向量数据库检索到的相关文档片段
    result: Optional[str] # 最终处理结果

def classify_intent(state: WorkflowState):
    query = state["user_query"].lower()

    if any(keyword in query for keyword in ["总结", "概述", "摘要"]):
        return {"intent": "summary"}

    if any(keyword in query for keyword in ["任务", "拆解", "开发事项", "待办"]):
        return {"intent": "task"}

    if any(keyword in query for keyword in ["风险", "隐患", "问题点", "难点"]):
        return {"intent": "risk"}

    return {"intent": "qa"}

def load_document_content(state: WorkflowState):
    docs = load_document(state["file_path"])
    full_text = "\n\n".join([doc.page_content for doc in docs])
    return {"document_content": full_text}

def run_summary(state: WorkflowState):
    result = summarize_document(state["document_content"])
    return {"result": result}

def run_task_gen(state: WorkflowState):
    result = generate_tasks(state["document_content"])
    return {"result": result}

def run_risk_extract(state: WorkflowState):
    result = extract_risks(state["document_content"])
    return {"result": result}

def run_qa(state: WorkflowState):
    docs = load_document(state["file_path"])
    split_docs = split_documents(docs, chunk_size=500, chunk_overlap=70)

    vectordb = build_vectorstore(
        split_docs,
        persist_directory="data/chroma_db_workflow",
        reset=True,
    )
    retriever = get_retriever(vectordb, k=3)
    retrieved_docs = retriever.invoke(state["user_query"])

    result = answer_question(retrieved_docs, state["user_query"])
    return {
        "retrieved_docs": retrieved_docs,
        "result": result,
    }

def route_by_intent(state: WorkflowState) -> Literal["run_summary", "run_task_gen", "run_risk_extract", "run_qa"]:
    intent = state["intent"]

    if intent == "summary":
        return "run_summary"
    if intent == "task":
        return "run_task_gen"
    if intent == "risk":
        return "run_risk_extract"
    return "run_qa"

def build_workflow():
    graph = StateGraph(WorkflowState)

    graph.add_node("load_document_content", load_document_content)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("run_summary", run_summary)
    graph.add_node("run_task_gen", run_task_gen)
    graph.add_node("run_risk_extract", run_risk_extract)
    graph.add_node("run_qa", run_qa)

    graph.add_edge(START, "load_document_content")
    graph.add_edge("load_document_content", "classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "run_summary": "run_summary",
            "run_task_gen": "run_task_gen",
            "run_risk_extract": "run_risk_extract",
            "run_qa": "run_qa",
        },
    )

    graph.add_edge("run_summary", END)
    graph.add_edge("run_task_gen", END)
    graph.add_edge("run_risk_extract", END)
    graph.add_edge("run_qa", END)

    return graph.compile()