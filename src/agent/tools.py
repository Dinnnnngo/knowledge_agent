# 从 loop.TOOLS 看模型能请求什么，再对照参数类与 @tool。查单走 procurement.client，制度文本可由应用注入检索器。
"""虚构采购单与制度检索。模型只看见显式注册的只读工具。"""
from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from src.rag import library
from src.procurement.client import query_order


# Pydantic 在运行时检查参数。strict 阻止自动类型转换，extra 禁止模型添加未声明的字段。
class OrderQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: str = ""


# 装饰器把函数封装成 LangChain 工具，说明文字会暴露给模型。传入单号后返回查单字典，空串交由下游提示补充。
@tool(args_schema=OrderQuery)
def lookup_purchase_order(order_id: str = "") -> dict:
    """按用户提供的采购单号 PO-加四位数字，只读查询星湾订单的金额（元）和状态。"""
    return query_order(order_id)


# Callable 在这里约定回调接收一个检索词、返回 Document 列表。类型标注本身不会执行查询或验证返回值。
PolicySearch = Callable[[str], list[Document]]


# 模型只提供一个查询字符串。去掉首尾空白以后是否还有有效内容，继续由业务层判断。
class PolicyQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    query: str


# 默认入口将检索词交给当前 library，返回片段或错误。循环注入 policy_search 时会跳过这个默认入口。
@tool(args_schema=PolicyQuery)
def search_policy(query: str) -> dict:
    """检索星湾采购制度原文和出处。query 应包含制度主题，例如星湾采购金额审批规定。"""
    return policy_result(query, library.search)


# 将 query 交给 search，再逐条提取来源和正文。统一成普通字典后，循环才能把证据编码为工具消息。
def policy_result(query: str, search: PolicySearch) -> dict:
    # 查询函数由应用传入，不能由模型通过工具参数选择索引路径。
    query = query.strip()
    if not 1 <= len(query) <= 500:
        return {"error": "invalid_query", "message": "请输入 1 至 500 字的制度检索词。"}
    docs = search(query)
    if not docs:
        return {"error": "no_evidence", "message": "没有检索到制度依据。"}
    return {
        "passages": [
            {"source": str(doc.metadata["source"]), "text": doc.page_content}
            for doc in docs
        ]
    }
