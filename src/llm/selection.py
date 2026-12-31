# V3 服务和评测脚本用 Selection 指定模型。先读 use_model 的作用域，再到 model.get_chat_model 看客户端如何接入 Usage。
"""请求内的模型选择。界面和评测入口在调用前选择模型，链和工具共用同一上下文。"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler

from src.llm.cloud import MODELS
from src.utils.config import OLLAMA_MODEL


# 继承 LangChain 回调基类。eq=False 保留对象身份比较，避免根据不断累加的计数把两个独立统计器视为相同。
@dataclass(eq=False)
class Usage(BaseCallbackHandler):
    """仅累计数字。一次用户操作可能既包含选工具，又包含工作流内部的多次生成。"""
    calls: int = 0
    reported: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed: float = 0.0
    retries: int = 0
    wait_s: int = 0
    # default_factory 每次构造都生成新字典，防止不同统计对象意外写入同一个阶段计时表。
    timings: dict[str, float] = field(default_factory=dict)

    # 把秒数累计到对应阶段。重复调用同名阶段会相加，不同阶段可嵌套，分项和不一定等于总耗时。
    def add_time(self, stage, seconds):
        self.timings[stage] = self.timings.get(stage, 0.0) + seconds

    # 每次聊天模型开始调用时计数，并可向上层发送进度。只记录次数，不持久化框架传进来的消息正文。
    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.calls += 1
        # 可选的请求内回调不属于 dataclass 字段，避免写入 SQLite 或评测报告。
        callback = getattr(self, "on_progress", None)
        if callback:
            callback(self.calls)

    # 框架成功回调。generations 先按输入分组再按候选分组，这里读取第一组首个候选的耗时与用量。
    def on_llm_end(self, response, **kwargs):
        meta = response.generations[0][0].message.response_metadata
        # Ollama 的服务端统计单位为纳秒，加载和生成时间均属于模型总耗时。
        for key, title in (("load_duration", "模型加载"), ("prompt_eval_duration", "提示处理"),
                           ("eval_duration", "正文与工具生成")):
            if isinstance(meta.get(key), (float, int)):
                self.add_time(title, meta[key] / 1e9)
        usage = getattr(response.generations[0][0].message, "usage_metadata", None)
        self._record(usage)

    # 失败回调尝试读取异常附带的用量，因为返回截断或校验失败的请求也可能已经生成了 Token。
    def on_llm_error(self, error, **kwargs):
        self._record(getattr(error, "usage", None))

    # 输入标准化的用量字典或 None。只在有报告时更新累计值和覆盖次数，不能用请求数推算实际用量。
    def _record(self, usage):
        if usage:
            self.input_tokens += usage["input_tokens"]
            self.output_tokens += usage["output_tokens"]
            self.reported += 1

    # 根据提供方和已报告的输入输出累计量返回代码内置的估算值。没有对应公式时返回零，不能据此认定服务免费。
    def list_cost(self, provider):
        # 北京百炼 qwen3.8-flash 每百万 Token 输入 0.8、输出 2.7 元。忽略赠额和缓存折扣。
        if provider == "qwen4":
            return (0.4 * self.input_tokens + 2.4 * self.output_tokens) / 1_000_000
        if provider == "qwen":
            return (0.8 * self.input_tokens + 2.7 * self.output_tokens) / 1_000_000
        return 0.0


# frozen 限制替换顶层字段，内嵌 Usage 仍可累计。repr=False 仅控制对象打印，不能据此把整个 Selection 序列化进日志。
@dataclass(frozen=True)
class Selection:
    provider: str = "local"
    api_key: str = field(default="", repr=False)
    consent: bool = False
    usage: Usage = field(default_factory=Usage, repr=False)

    on_retry: Callable[[str], None] | None = field(default=None, repr=False)
    on_stage: Callable[[str], None] | None = field(default=None, repr=False)

    # 按属性读取本轮模型名，供显示和追踪。local 使用环境配置，其余键映射到固定的云端型号。
    @property
    def label(self):
        return OLLAMA_MODEL if self.provider == "local" else MODELS[self.provider]

    # 返回是否满足本地调用前提。云端同时要求提供方受支持、已获同意且有密钥，这一步没有发网络请求。
    @property
    def ready(self):
        return self.provider == "local" or (
            self.provider in MODELS and self.consent and bool(self.api_key.strip())
        )


# ContextVar 让 LangGraph 内部调用沿用当前请求的设置，不能全局切换环境变量或缓存带密钥的模型。
_active = ContextVar("chat_selection", default=None)


# 模型工厂读取当前上下文中的选择。未进入 use_model 时返回 None，工厂按本地配置构造客户端。
def current_selection():
    return _active.get()


# 给 with 块安装已就绪的模型选择，并重置本次阶段计时。退出时累计运行时间，即使抛错也恢复外层选择。
@contextmanager
def use_model(selection: Selection):
    if not selection.ready:
        raise ValueError("请填写对应平台的 API Key，并确认云端数据发送范围。")
    # 令牌表示设置之前的上下文，嵌套调用不能简单清成 None。类似 C++ 作用域守卫，这里依靠 finally 而非对象析构。
    token = _active.set(selection)
    selection.usage.timings.clear()
    start = perf_counter()
    try:
        yield
    finally:
        duration = perf_counter() - start
        selection.usage.elapsed += duration
        selection.usage.timings["总计"] = duration
        _active.reset(token)


# 把一段操作包在 with measure(阶段名) 中，退出时把秒数记给当前统计器。未绑定模型也可以执行，不会吞掉异常。
@contextmanager
def measure(stage):
    choice = current_selection()
    start = perf_counter()
    try:
        yield
    finally:
        if choice:
            choice.usage.add_time(stage, perf_counter() - start)
