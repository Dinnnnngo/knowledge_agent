from langchain_core.prompts import ChatPromptTemplate
from src.llm.model import get_chat_model


QA_TEMPLATE = """
你是一名企业知识助手。请严格基于提供的上下文回答问题。

要求：
1. 只能根据上下文回答，不要使用上下文之外的知识补充。
2. 如果上下文不足以回答问题，请明确说：“根据当前文档内容，无法确定”。
3. 回答请使用中文，尽量简洁、准确。
4. 如果上下文中有明确事实，请直接给出结论。

上下文：
{context}

问题：
{question}
"""

def build_context(retrieved_docs):
    parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        parts.append(f"[片段{i}]\n{doc.page_content}")
    return "\n\n".join(parts)

def build_qa_chain():
    prompt = ChatPromptTemplate.from_template(QA_TEMPLATE)
    model = get_chat_model(temperature=0.1)
    return prompt | model

def answer_question(retrieved_docs, question: str, return_context: bool = False):
    context = build_context(retrieved_docs)
    chain = build_qa_chain()

    result = chain.invoke({
        "context": context,
        "question": question,
    })

    answer = result.content

    if return_context:
        return {
            "answer": answer,
            "context": context,
        }

    return answer