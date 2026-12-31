# 单文档风险提取。从 workflow.run_risk_extract 进入文件末尾的函数，再读模板及 document_output 的校验逻辑。
# 这里处理一批能装下的全文；分批时改走 long_document.merge_risks，使用独立的 JSON 结构和引文检查。
from langchain_core.prompts import ChatPromptTemplate

from src.chains.document_output import invoke_document_chain
from src.chains.quality import risk_check
from src.llm.model import get_chat_model


# 构造风险提取管道交给执行器。system 指定内容和输出结构，human 插入选中文档全文及可选纠正提示。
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
  - 原文依据（逐字引用）：
  - 可能影响（明确标注推断）：
- 风险2：
  - 原文依据（逐字引用）：
  - 可能影响（明确标注推断）：

潜在信息缺口：
- 信息缺口1
- 信息缺口2

建议关注点：
- 建议1
- 建议2

每条建议须写明具体动作和对象，不能只写风险编号或“跟进风险1”。省略时间、金额。不要将普通预算用途或已完成事项单独推断为风险。不要推测距离交付日还有多少时间。
5. 如果文档内容过于简单，无法识别明确风险，请说明“根据当前文档内容，只能识别有限的潜在风险”。
所有提到的时间（含介词和前后限定）、金额、预算用途、责任主体均逐字沿用原文；不要自行补全相对日期、提前截止时间或转移预算用途。原文未交代的关系只可列为待确认。"""
            ),
            (
                "human",
                """请分析以下文档中的风险：

<document>
{content}
</document>
请将所有具体日期、星期和金额只放在“原文依据”字段。其余字段用“报告提交”或原文中的事项名称指代，不再提及日期、期限或金额。
{correction}"""
            ),
        ]
    )

    # partial 预填空纠正提示，调用时仍可覆盖。这样首次和纠正轮次共用一份模板。
    prompt = prompt.partial(correction="")
    # 模板要求区分原文与推断。这里没有逐条比对引文的程序，不能把模型推断当成原文事实。
    model = get_chat_model(temperature=0.2)
    return prompt | model


# 接收加载节点拼好的 content，执行管道并返回风险提取文本。上游将它写入图状态的 result。
def extract_risks(content: str):
    # risk_check 作为回调传入，执行器在拿到正文后调用它，检查字段和建议是否存在明显缺陷。
    return invoke_document_chain(build_risk_extract_chain(), content, risk_check)
