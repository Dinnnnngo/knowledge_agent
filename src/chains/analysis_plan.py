# 从 API 的 preview 或工作流节点的 plan 入手，再读 _batches → _sections；long_document 按同样规则消费分批结果。
# 多文档分析也复用这里的正文切分与预算，另在 multi_analysis 中分配引文名额。
"""单文档分析计划。页面预览和 LangGraph 执行共用同一分组算法。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.chains.task_gen import task_passages
from src.ingest.loader import load_document
from src.llm.selection import current_selection

# 产品侧每批正文的字符 / UTF-8 字节 / 任务句数预算，不等同于供应商公布的上下文长度。
# 字节上限对中文偏保守，给模板、JSON 编号、校验纠正和输出留空间。
BUDGETS = {"local": (4500, 5600, 18), "qwen4": (24000, 48000, 64), "glm": (12000, 24000, 40)}
MAX_CHARS = 120_000
MAX_PARTS = 16
FAN_IN = 3


# 上层可以单独捕获这种 ValueError 子类，向用户说明超限原因，同时保留普通解析错误的处理路径。
class AnalysisLimit(ValueError):
    """只携带可直接显示的本地固定提示。"""


# 将加载器的分页结果按顺序拼成全文，供单篇分析和预估使用；检索场景需另保留逐页元数据。
def full_text(path):
    return "\n\n".join(doc.page_content for doc in load_document(str(path)))


# 取当前请求的进度回调并传入阶段说明。没有绑定回调的独立运行仍可计算，函数不返回分析结果。
def stage(message):
    choice = current_selection()
    if choice and choice.on_stage:
        choice.on_stage(message)


# 生成器逐次交出正文子串；调用者继续迭代时从 yield 之后恢复，保留当前下标。
def _sections(text, chars, size):
    # 不用带重叠的检索片段。按原顺序消费全部字符，优先选段落边界，其次是句末。
    start = 0
    while start < len(text):
        window = text[start:start + chars]
        if len(window.encode()) > size:
            # 字节边界可能落在汉字内部。暂时忽略半个字符，随后仅按完整字符数移动 start，下一批会重新读取它。
            window = window.encode()[:size].decode("utf8", errors="ignore")
        end = len(window)
        if start + end < len(text):
            for delim in ("\n\n", "\n", "。", ". ", "；", " "):
                pos = window.rfind(delim, end * 2 // 3)
                if pos >= 0:
                    end = pos + len(delim)
                    break
        yield window[:end]
        start += end


# 按模式产出不同形状的批次：普通正文每次得到字符串，任务分类每次得到句子列表。
def _batches(text, provider, mode):
    chars, size, lines = BUDGETS.get(provider, BUDGETS["local"])
    if mode != "task":
        for section in _sections(text, chars, size):
            if section.strip():
                yield section
        return
    # 先切出任务原句，极长句再拆。编号在 classify_tasks 构造模型请求时才按批次生成。
    batch, length, weight = [], 0, 0
    for sentence in task_passages(text):
        for part in _sections(sentence, chars, size):
            if not part.strip():
                continue
            n = len(part.encode())
            # 任一维度即将超限就先交出当前批次；恢复执行后才将本次 part 放进新批次，末批由循环外补交。
            if batch and (length + len(part) > chars or weight + n > size or len(batch) >= lines):
                yield batch
                batch, length, weight = [], 0, 0
            batch.append(part)
            length += len(part) + 1
            weight += n + 1
    if batch:
        yield batch


# 分组只切列表，不合并内容；预估和真实摘要必须共用 FAN_IN，否则页面请求数会偏离执行计划。
def groups(items):
    for i in range(0, len(items), FAN_IN):
        yield items[i:i + FAN_IN]


# Plan 把可执行的分批内容和预计请求数打包返回。类型标注不会在运行时自动校验列表元素类型。
@dataclass
class Plan:
    parts: list
    calls: int

    # 预览只需要批数和请求数，不能把 parts 中的正文一起序列化。
    def estimate(self):
        return {"parts": len(self.parts), "calls": self.calls}


# 根据全文、任务和可选供应商生成计划。执行时未显式指定供应商就读取本次选择，超限立即停止。
def plan(text, mode, provider=None):
    if not text.strip():
        raise ValueError("文档为空")
    if len(text) > MAX_CHARS:
        raise AnalysisLimit(f"文档超过 {MAX_CHARS:,} 字符的分析上限，请按章节拆分。知识库仍可检索。")
    if not provider:
        choice = current_selection()
        provider = choice.provider if choice else "local"
    parts = []
    # 任务需要逐句分类，大量短句会先触及输出预算，单独允许更多小批次。
    limit = 24 if mode == "task" else MAX_PARTS
    for batch in _batches(text, provider, mode):
        if len(parts) == limit:
            raise AnalysisLimit(f"当前模型需要超过 {limit} 批分析，请按章节拆分或换用更大上下文的模型。")
        parts.append(batch)
    if not parts:
        raise ValueError("文档为空")
    calls = len(parts)
    if mode == "summary" and calls > 1:
        level = parts
        # 例如 4 批先写 4 份笔记，前三份合并一次，第四份直通，最后再生成一次，共 6 次，未计重试。
        while len(level) > FAN_IN:
            batches = list(groups(level))
            calls += sum(len(batch) > 1 for batch in batches)
            level = batches
        calls += 1  # 最后一次将局部笔记整理成全文结构
    return Plan(parts, calls)


# 装饰器以所有实参为缓存键。modified 和 size 虽未在函数体中使用，仍参与区分文件版本。
@lru_cache(maxsize=32)
def _preview(path, modified, size, provider):
    text = full_text(path)
    result = {"chars": len(text)}
    for mode in ("summary", "task", "risk"):
        try:
            result[mode] = plan(text, mode, provider).estimate()
        except AnalysisLimit as exc:
            result[mode] = {"error": str(exc)}
    return result


# 接收服务端路径和供应商，返回各模式的预估或超限说明。缓存命中时返回相同对象，调用者应避免就地修改。
def preview(path: Path, provider):
    # 缓存只保存计数。实际运行仍从选中文件读取，不信任前端估算。
    stat = path.stat()
    return _preview(path, stat.st_mtime_ns, stat.st_size, provider)
