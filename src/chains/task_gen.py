# 从 workflow.run_task_gen 进入，单批读 generate_tasks，多批读 long_document.merge_tasks；两者共用 classify_tasks。
# 模型负责分类，程序按编号取回原句。这样可以保留责任主体和日期措辞，分类是否正确仍需核对。
"""Select actionable source passages and render the validated selections."""
import json
import re
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, PositiveInt

from src.llm.model import get_chat_model, require_text


# Pydantic 基类提供运行时检查。子类继承严格类型和禁止多余字段的策略，能拒绝拼错的字段名。
class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


# 每个原文片段对应一个判断。PositiveInt 拦截零和负数；允许省略的字段由下面的默认值补齐。
class Decision(Selection):
    source: PositiveInt
    kind: Literal["当前待办", "条件任务", "背景"]
    # 字段是否必填还取决于 kind。先允许 None，再在渲染前检查当前待办的优先级等业务约束。
    priority: Literal["高", "中", "低"] | None = None
    condition: str = ""
    status: Literal["未触发", "待确认"] | None = None
    status_source: PositiveInt | None = None


# 外层对象持有一组 Decision。model_validate 会递归检查数组中每个元素，随后可用点号访问字段。
class TaskList(Selection):
    decisions: list[Decision]


# 返回接收编号原文和纠正提示的链。示例里的双花括号会变成 JSON 字面量，单花括号留给模板变量。
def build_task_gen_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", """阅读整份文档，然后逐句分类。每个原句编号必须出现一次，保持原顺序。
当前待办：原文直接安排执行的事项，包括“请”“须”等命令，以及明确分配给某组的交付安排。已触发的条件任务也归为当前待办。
条件任务：需要满足某条件才执行的事项。提取原文触发条件，不得另行分派条件本身。
背景：其余内容，包括标题、预算、补助标准、人员未定、已完成或已取消的行动、条件是否成立的说明。
返回 JSON 对象，decisions 数组为每句给出一项：
当前待办示例 {{"source":1,"kind":"当前待办","priority":"中"}}
背景示例 {{"source":2,"kind":"背景"}}
条件任务示例 {{"source":3,"kind":"条件任务","condition":"原句中的条件短语","status":"未触发","status_source":4}}
条件状态无依据时用“待确认”，省略 status_source。仅返回 JSON。"""),
        ("human", "请逐句处理以下原文：\n{content}\n{correction}"),
    ]).partial(correction="")
    # bind 为调用绑定 JSON 格式，不能保证字段或语义满足项目约束，解析后还要校验。
    return prompt | get_chat_model(temperature=0).bind(format="json")


# 输入已解析的 TaskList 和原文列表，核对编号和引用后生成 Markdown 字符串，供工作流返回页面。
def render_tasks(tasks, passages):
    # 嵌套函数捕获外层 passages。类似只读使用外部变量的 C++ lambda，这里通过 Python 闭包查找名字。
    def source(index):
        if index > len(passages):
            raise ValueError("引用编号超出原文范围")
        # 模型使用一基编号，列表从零开始。下界已由 PositiveInt 检查，避免 0 意外读到最后一项。
        return passages[index - 1]

    current = {}
    conditional = {}
    # 收集所有编号，排序后与 1 到 N 逐项比较。只比较集合会漏掉重复编号；这里允许返回顺序不同。
    indices = [item.source for item in tasks.decisions]
    if sorted(indices) != list(range(1, len(passages) + 1)):
        raise ValueError("每个原句必须恰好分类一次")
    for item in tasks.decisions:
        quote = source(item.source)
        # 背景也必须参与覆盖检查，但不显示在清单中。这样能区分“没有任务”和“模型漏掉了句子”。
        if item.kind == "背景":
            continue
        if re.search(r"(?<![未不])已(?:经)?(?:完成|取消|撤销)", quote) and not re.search(
                r"[，,；;]|还需|仍需|须|请|后续|然后|若|如果|尚未|未完成", quote):
            raise ValueError("已完成、取消或撤销的记录应归入背景")
        if item.kind == "当前待办":
            if not item.priority:
                raise ValueError("当前待办缺少建议优先级")
            # 字典以原文为键，setdefault 保留首次写入的优先级。不同措辞描述的同一动作仍可能重复。
            current.setdefault(quote, item.priority)
            continue
        if not item.status:
            raise ValueError("条件任务缺少当前状态")
        condition = item.condition.strip()
        evidence = source(item.status_source) if item.status_source else ""
        # any 找到包含该短语的原文便停止。这里只确认字面出现，不能保证它就是这条任务的真实触发条件。
        if not condition or not any(condition in passage for passage in passages):
            raise ValueError("触发条件必须逐字摘自原文")
        if item.status == "未触发" and not evidence:
            raise ValueError("未触发状态缺少原文依据")
        # 此处只检查已经登记的当前待办。若不同编号具有相同原文且条件项先出现，这个判断无法覆盖反向冲突。
        if quote in current:
            raise ValueError("同一原句被分入不同任务状态")
        row = f"{quote}\n   - 触发条件：{condition}\n   - 当前状态：{item.status}"
        if evidence:
            row += f"（原文：{evidence}）"
        # 元组作键，原句和条件都相同才合并。状态证据由 status_source 指向原文，可在页面核对。
        conditional.setdefault((quote, condition), row)

    # 用固定标题和本地编号控制清单格式。没有当前任务时仍输出明确提示，避免空正文被误解为生成失败。
    lines = ["### 当前待办"]
    for i, (quote, priority) in enumerate(current.items(), 1):
        lines.append(f"{i}. {quote}（建议优先级：{priority}）")
    if not current:
        lines.append("无明确的当前待办。")
    lines.extend(["", "### 条件任务"])
    lines.extend(f"{i}. {row}" for i, row in enumerate(conditional.values(), 1))
    if not conditional:
        lines.append("无。")
    return "\n".join(lines)


# 单文档全文进入这里。切分是为了给判断建立可回查的编号，和 RAG 入库时带重叠的分块目的不同。
def task_passages(content: str):
    # Separate a trailing status note, while keeping a condition and its action together.
    # 正则前后查找可在标点旁定位边界。逗号后若紧跟“负责人尚未确定”一类说明，会尝试把状态单独分出。
    boundary = r"(?<=[。！？；;])|(?<=[.!?])\s+|[\r\n]+|，(?=[^，。]{0,16}(?:尚未|仍未))"
    passages = [part.strip() for part in re.split(boundary, content) if part.strip()]
    if not passages:
        raise ValueError("任务拆解需要非空原文")
    return passages


# 传入一批原句，返回通过检查的 TaskList。先试渲染以便及时纠错；多批调用方还要调整编号，不能直接返回文本。
def classify_tasks(passages):
    # 先生成一基编号文本发给模型，保留原列表用于回查。若对两份数据单独排序，编号就会指错。
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(passages, 1))
    chain = build_task_gen_chain()
    correction = ""
    for _ in range(2):
        # 模型调用在 try 外，网络超时直接向上传播。下面只对返回内容的 ValueError 重试一次。
        message = chain.invoke({"content": numbered, "correction": correction})
        try:
            # 即使有部分正文，length 也可能表示到达生成上限。拒绝半份结果可防止遗漏待办。
            if message.response_metadata.get("done_reason") == "length":
                raise ValueError("输出被截断")
            raw = require_text(message)
            # fullmatch 只剥掉完整包住 JSON 的代码围栏。DOTALL 允许中间的捕获组跨多行。
            fence = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", raw, re.DOTALL | re.IGNORECASE)
            payload = json.loads(fence[1] if fence else raw)
            # 兼容本地模型直接返回数组的情况。统一成对象后，结构校验和业务覆盖检查依次执行。
            if isinstance(payload, list):
                payload = {"decisions": payload}
            tasks = TaskList.model_validate(payload)
            render_tasks(tasks, passages)  # 在单批内完成覆盖与依据校验，支持原有纠错。
            return tasks
        except ValueError as exc:
            correction = (f"原文共有 {len(passages)} 条，编号 1 到 {len(passages)}，"
                          "每个编号只分类一次。请勿自行拆分或增添编号，完整返回 JSON。")
            last_error = exc
    # from 保留最后一次错误作为异常原因。页面显示外层提示，调试时可追溯解析或校验失败的位置。
    raise ValueError("任务清单未通过完整性或原文检查，请重试或拆分文档。") from last_error


# 单批入口接收全文，按相同的 passages 列表完成分类和最终渲染，返回可直接展示的任务清单。
def generate_tasks(content: str):
    passages = task_passages(content)
    return render_tasks(classify_tasks(passages), passages)
