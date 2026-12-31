# ChatService._turn 使用的追问辅助函数。先读两个 followup 判定，再看文档问题拼接和制度回答生成。
"""把省略式追问补成可独立检索的问题。只有用户提出的条件可以延续，事实必须重新检索。"""
import re
from hashlib import sha256

import httpx
from langchain_core.documents import Document

from src.agent.documents import document_error, qa_result
from src.chains.qa import answer_question
from src.llm.cloud import CloudError
from src.rag import library


# 将制度筛选结果转成统一 QA 结果或拦截消息。无匹配时直接返回，不让模型补猜。
def policy_answer(decision):
    """先按企业、主题、金额筛选制度，只有本轮命中原文才交给问答链。"""
    if decision["message"]:
        return {"message": decision["message"], "error": "guard"}
    # 列表推导式把每条制度包装成 LangChain Document，正文与出处分开，方便后续按序引用。
    docs = [Document(page_content=row["text"], metadata={"source": row["source"]})
            for row in decision["rows"]]
    try:
        return qa_result(answer_question(docs, decision["query"]), docs)
    except CloudError as exc:
        return {"error": "cloud_error", "message": str(exc)}
    # 超时也可能属于传输异常，因此先捕获更具体的异常，保留有针对性的提示。
    except (httpx.TimeoutException, TimeoutError):
        return {"error": "tool_timeout", "message": "制度问答超时，请重试或切换到制度浏览。"}
    except (httpx.TransportError, ConnectionError):
        return {"error": "tool_unavailable", "message": "无法连接模型，请检查服务或切换到制度浏览。"}
    except Exception as exc:
        error = document_error(exc)
        if error["error"] != "invalid_citation":
            return error
        # 引用失败只展示可逐字核对的条款，不用模型未通过校验的结论。
        answer = "模型引用未通过校验，以下为匹配的制度原文。未列明的情况无法确定。\n\n"
        answer += "\n\n".join(f"- {d.page_content} [片段{i}]" for i, d in enumerate(docs, 1))
        # ** 展开字典，后写的 error 字段明确标注降级，展示原文不等于模型回答通过校验。
        return {**qa_result(answer, docs), "error": "invalid_citation"}


# 判断一句话像不像订单试算或依据追问，返回布尔值。调用方还需确认存在上轮订单。
def order_followup(question):
    return bool(re.search(r"^(?:那|如果|假如|假设|若|降低?到|试算).{0,12}[\d千万百]|"
                          r"^(?:那)?(?:为什么|依据是什么|原来呢|实际金额|实际呢|按实际)", question)
                and not re.search(r"PO|星湾|云川|文档|制度库|报销|上传|总结|提交|发起", question, re.I))


# 判断是否可能省略了文档主题。先排除换任务的明确信号，再匹配短问句，属于启发式规则。
def doc_followup(question):
    if re.search(r"(?<![a-z])PO(?![a-z])|采购单|订单|星湾|云川|企业制度|企业知识库|"
                 r"审批|办事大厅|总结|拆解|提取风险|切换|换个问题", question, re.I):
        return False
    return bool(re.search(r"^(?:那|还有|再说|接着|它|他|她|其中|该项目|这个项目|这项|上述|刚才|"
                          r"前者|后者|为什么|什么时候|何时|由谁|谁负责|依据是什么|具体|分别)"
                          r"|^.{1,20}呢[？?。]*$|^(?:负责人|预算|日期|金额|时间|截止日期|验收时间)(?:是|有|[？?])", question))


# 根据本轮请求和旧状态返回二元组，第一项供检索，第二项留给下一轮。
def document_question(req, prior):
    # 切换文件范围、重建索引、切换推理提供方后，不再转发此前的问题。
    try:
        version = library.active().get("version")
    except (ValueError, OSError, AttributeError):
        version = None
    # 先去重、排序再比较，使同一范围换序不影响记忆。归档集合的摘要用于发现可见性变化。
    boundary = dict(version=version, files=sorted(set(req.document_ids)), provider=req.provider,
                    archived=sha256("".join(sorted(library.archived_ids())).encode()).hexdigest())
    # 版本读取失败时也不沿用上一轮上下文，避免将已失效范围内的问题传给模型。
    same = version and prior.get("boundary") == boundary
    questions = prior.get("questions", []) if same and doc_followup(req.question) else []
    query = req.question
    if questions:
        query = ("前文问题（仅用于理解指代，不是证据）：" + " / ".join(questions)
                 + "\n只回答本次追问：" + req.question)
    # 保存起始主题和最近一问，绝不把拼接后的字符串重复存回，避免上下文越滚越长。
    return query, dict(boundary=boundary, questions=questions[:1] + [req.question])
