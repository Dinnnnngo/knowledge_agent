from langchain_core.prompts import ChatPromptTemplate

from src.llm.model import get_chat_model


def build_summary_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """你是一名专业的企业文档分析助手。你的任务是根据提供的文档内容，输出清晰、准确、简洁的中文总结。

输出要求：
1. 只基于给定文档内容总结，不要补充文档之外的信息。
2. 语言简洁清楚，适合业务阅读。
3. 总结结果按以下结构输出：
   一句话概述：
   关键要点：
   - 要点1
   - 要点2
   - 要点3
   主题/目标：
4. 如果文档内容不足，请明确说明信息有限。"""
            ),
            (
                "human",
                """请总结以下文档内容：

<document>
{content}
</document>"""
            ),
        ]
    )

    model = get_chat_model(temperature=0.2)
    return prompt | model


def summarize_document(content: str):
    chain = build_summary_chain()
    result = chain.invoke({"content": content})
    return result.content.strip()