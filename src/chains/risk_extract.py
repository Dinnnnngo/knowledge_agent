from langchain_core.prompts import ChatPromptTemplate

from src.llm.model import get_chat_model


def build_risk_extract_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """你是一名企业文档风险分析助手。你的任务是基于给定文档内容，识别其中可能存在的风险点、实现难点和信息缺口。

要求：
1. 优先基于文档内容识别风险，不要凭空编造具体事实。
2. 可以做合理推断，但如果属于推断，请明确说明是“潜在风险”或“信息不足导致的风险”。
3. 回答使用中文，简洁、清晰、专业。
4. 请按以下结构输出：

核心风险：
- 风险1：
  - 原因：
  - 可能影响：
- 风险2：
  - 原因：
  - 可能影响：

潜在信息缺口：
- 信息缺口1
- 信息缺口2

建议关注点：
- 建议1
- 建议2

5. 如果文档内容过于简单，无法识别明确风险，请说明“根据当前文档内容，只能识别有限的潜在风险”。"""
            ),
            (
                "human",
                """请分析以下文档中的风险：

<document>
{content}
</document>"""
            ),
        ]
    )

    model = get_chat_model(temperature=0.2)
    return prompt | model


def extract_risks(content: str):
    chain = build_risk_extract_chain()
    result = chain.invoke({"content": content})
    return result.content.strip()