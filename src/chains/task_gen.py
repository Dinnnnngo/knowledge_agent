from langchain_core.prompts import ChatPromptTemplate

from src.llm.model import get_chat_model


def build_task_gen_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """你是一名企业文档分析助手。你的任务是根据给定文档内容，提炼出可执行的任务拆解结果。

要求：
1. 只能基于文档内容进行拆解，不要补充文档之外的具体事实。
2. 输出使用中文，表达清晰、简洁、可执行。
3. 请按以下结构输出：

开发任务：
- 任务1
- 任务2
- 任务3

测试任务：
- 任务1
- 任务2

风险点：
- 风险1
- 风险2

优先级建议：
- 高优先级：
- 中优先级：
- 低优先级：

4. 如果文档内容不足以支持某部分拆解，请明确说明信息有限。"""
            ),
            (
                "human",
                """请根据以下文档内容进行任务拆解：

<document>
{content}
</document>"""
            ),
        ]
    )

    model = get_chat_model(temperature=0.2)
    return prompt | model


def generate_tasks(content: str):
    chain = build_task_gen_chain()
    result = chain.invoke({"content": content})
    return result.content.strip()