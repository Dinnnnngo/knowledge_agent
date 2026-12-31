# 从 loop 或文档服务进入 execute_document，按 _ROUTES 对接 graph.workflow，再看 qa_result 如何整理证据。
# 这里处理知识问答和单文件分析。V3 的多文档联合分析另有 multi_analysis 路径。
"""四个文档工具共享原工作流。模型选操作，应用提供原问题与可信的文件选择。"""
from pathlib import Path
import re

import httpx
from src.llm.cloud import CloudError
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, ValidationError

from src.chains.qa import cited_indices
from src.chains.analysis_plan import AnalysisLimit
from src.graph import workflow
from src.rag import library


# 没有字段也是一种入参约定。模型只能选择操作，文件范围由应用持有，不能让模型替用户改路径。
class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


# 继承 StructuredTool，保留框架的工具描述与调用接口，只收紧参数转换这一步。
class DocumentTool(StructuredTool):
    # LangChain 对零字段工具会直接丢弃传入字段。先做显式校验，让直接 invoke 也拒绝额外参数。
    # 覆盖框架的入参转换钩子。校验模型输入后返回空的位置参数元组和关键字字典，调用编号不参与选文件。
    def _to_args_and_kwargs(self, tool_input, tool_call_id):
        NoArguments.model_validate(tool_input)
        return (), {}


_ROUTES = {
    "knowledge_qa": ("qa", "按用户原问题检索活动知识库，回答文档中的事实问题并标出片段引用。"),
    "summarize_document": ("summary", "总结当前选中文档的主要内容、重点与结论。"),
    "generate_tasks": ("task", "根据当前选中文档拆解任务、待办事项和优先级。"),
    "extract_risks": ("risk", "提取当前选中文档中的风险、影响、信息缺口与建议。"),
}


# 根据名称和说明生成一个工具实例，供 DOC_TOOLS 注册。每次调用工厂都会留下各自绑定的 name。
def _make_tool(name, description):
    # config 由应用注入，不在模型能填的参数表里。Agent 也可直接调用下方的统一执行入口。
    # 工具被直接调用时，框架注入 RunnableConfig。闭包读取当前工具名，将原始问题、文件交给统一入口并返回结果字典。
    def run(config: RunnableConfig) -> dict:
        context = config.get("configurable", {})
        return execute_document(name, {}, context.get("question"), context.get("selected"))

    return DocumentTool.from_function(
        func=run, name=name, description=description + "无需参数。", args_schema=NoArguments,
    )


DOC_TOOLS = {name: _make_tool(name, desc) for name, (_, desc) in _ROUTES.items()}


# 将错误码与可展示提示封装在一起，前者供程序判断分支，后者供界面解释如何恢复。
def _error(code, message):
    return {"error": code, "message": message}


# 把模型回答和检索候选转换为含引用标志的证据列表。无效引用返回错误字典，避免界面展示错配的来源。
def qa_result(answer, docs):
    # 保持原检索顺序，首条即 [片段1]。编号有效只代表能定位候选，语义支持仍需对照原文。
    cited = cited_indices(answer, len(docs))
    # 纯拒答去掉多余引用；部分有据的回答仍需保留已证实内容，并检查所有引用。
    if re.fullmatch(r"(?:根据(?:当前|现有)文档内容[，,]?)?无法确定[。.！! ]*(?:\s*\[片段\d+\][。.]?)*", answer):
        answer = "根据当前文档内容，无法确定。"
        cited.clear()
    # 引用从 1 开始，Python 列表从 0 开始。any 按需检查，遇到空片段或异常引用格式就拒绝这次输出。
    elif (not cited or any(not docs[i - 1].page_content.strip() for i in cited)
          or any(token not in {f"[片段{i}]" for i in cited}
                 for token in re.findall(r"\[片段[^\]]*\]", answer))):
        return _error("invalid_citation", "回答缺少有效片段引用，无法确认结论，请重新提问。")

    passages = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page")
        source = Path(str(doc.metadata.get("source") or "未知来源")).name
        passages.append({"source": source, "page": page if type(page) is int else None,
                         "text": doc.page_content, "cited": i in cited})
    return {"answer": answer, "intent": "qa", "source": "知识库", "passages": passages}


# 从白名单工具名取得图的意图，传入应用掌握的问题或文件路径。调用方统一收到答案与来源，或带错误码的提示。
def execute_document(name: str, args: dict, question: str, selected: Path | None) -> dict:
    if name not in DOC_TOOLS:
        return _error("unknown_tool", "不支持此文档工具。")
    try:
        NoArguments.model_validate(args)
    except ValidationError:
        return _error("invalid_arguments", "文档工具不接受参数，请勿指定路径或改写问题。")

    intent = _ROUTES[name][0]
    state = {"intent": intent, "user_query": question}
    try:
        if intent == "qa":
            if not isinstance(question, str) or not question.strip():
                return _error("missing_question", "请先输入知识库问题。")
            # 原图的 library.search 会检查活动版本、嵌入模型和索引文件。查询失败也不自动建库。
        else:
            # 同时核对文件登记、存在性和解析后的路径归属。只检查文件名无法防止链接指向上传目录以外。
            if (not isinstance(selected, Path) or selected not in library.uploads()
                    or not selected.is_file()
                    or not selected.resolve().is_relative_to((library.ROOT / "uploads").resolve())):
                return _error("missing_document", "请先上传并选择当前列表中的有效文档。")
            # 文件名不能成为选取本地路径的指令。若用户明说了另一份文件，不能悄悄分析当前选择。
            remaining = (question or "").casefold().replace(selected.name.casefold(), "")
            if re.search(r"\.(?:txt|pdf|md)(?![a-z0-9_])", remaining):
                return _error("document_mismatch", "提到的文件与当前选择不一致，请在侧栏选好一份文档再分析。")
            state["file_path"] = str(selected)

        # invoke 接收初始状态字典，图按 intent 选择节点。返回的是合并后的状态，正文在 result 键，候选在 retrieved_docs。
        result = workflow.build_workflow().invoke(state)
        answer = result.get("result")
        if not isinstance(answer, str) or not answer.strip():
            return _error("empty_answer", "模型未返回正文，请重试。")
        if intent == "qa":
            return qa_result(answer.strip(), result.get("retrieved_docs") or [])
        return {"answer": answer.strip(), "intent": intent,
                "source": f"{selected.name} · {selected.parent.name[:6]}", "passages": []}
    except CloudError as exc:
        return _error("cloud_error", str(exc))
    except (TimeoutError, httpx.TimeoutException):
        return _error("tool_timeout", "文档处理超时，请检查本地模型后重试。")
    except FileNotFoundError:
        return _error("missing_document", "找不到文档，请重新选择。")
    except (ConnectionError, httpx.TransportError):
        return _error("tool_unavailable", "无法连接本地 Ollama，请检查服务是否已启动。")
    except Exception as exc:
        return document_error(exc)


# 将图或检索层的异常归类成调用方可处理的字典。部分类型按消息前缀识别，调整下游文案时需同步核对映射。
def document_error(exc):
    if isinstance(exc, library.ScopeError):
        return _error("invalid_scope", "文档范围不可用，请重新选择已索引的文件，或检查索引版本。")
    if isinstance(exc, AnalysisLimit):
        return _error("document_too_long", str(exc))
    # 加载器的异常可能附有绝对路径。只把已知情形转换为固定提示，不向模型和页面转发异常正文。
    if getattr(exc, "status_code", None) == 404:
        return _error("missing_model", "本地模型不可用，请核对 Ollama 已安装的模型。")
    for prefix, code, message in (
        ("请先构建知识库", "missing_library", "没有可用的活动索引，请先构建知识库。"),
        ("Embedding 模型已更改", "embedding_changed", "向量模型已更改，请重新构建知识库。"),
        ("中间笔记过长", "quality", "分段笔记超出预算，未生成不完整的总结。请缩短材料或更换模型。"),
        ("风险引用未通过", "quality", "有分段的风险依据无法核实，未返回部分结果。请重试。"),
        ("任务清单未通过", "quality", "任务编号或原文依据未通过校验，请重试或缩短材料。"),
        ("文档为空", "empty_document", "文档为空或无法提取正文，请选择含文字的文档。"),
        ("输出校验失败", "quality", "输出校验失败，关键字段遗漏或建议不具体，请重试。"),
        ("回答缺少有效", "invalid_citation", "回答缺少有效引用，无法核实，请重试。"),
        ("模型未返回正文", "empty_answer", "模型未返回正文，请重试。"),
        ("加载文档失败", "load_failed", "无法加载文档，请检查文件格式与编码。"),
    ):
        if str(exc).startswith(prefix):
            return _error(code, message)
    return _error("tool_error", "文档处理失败，请检查文档和所选模型后重试。")

