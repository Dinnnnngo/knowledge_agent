# V3 的 Agent 调度与文档链也从这里取得客户端。沿 selection.use_model → get_chat_model 识别本轮走本地还是云端。
# 四条链共用的聊天模型入口。先读 utils/config.py，再看模型构造参数和消息正文检查。向量模型另见 rag/embeddings.py。
import httpx

from langchain_ollama import ChatOllama
from src.llm.cloud import make_cloud_model
from src.llm.selection import current_selection
from src.utils.config import OLLAMA_BASE_URL, OLLAMA_MODEL

# 返回可组合的聊天客户端，链执行时才发起生成。temperature 控制采样，星号后 reasoning 必须按名称传入。
# bool 与 None 的联合类型允许交给模型默认处理；当前默认显式关闭推理，降低生成预算耗在推理阶段的风险。
def get_chat_model(temperature: float = 0.2, *, reasoning: bool | None = False):
    # reasoning 参数交给下方 ChatOllama。云端关闭思考的字段由 cloud._CloudChat 按平台设置。
    choice = current_selection()
    if choice and choice.provider != "local":
        client = make_cloud_model(choice.provider, choice.api_key, temperature)
        if choice.on_retry and choice.provider == "glm":
            # GLM 绑定重试回调时，闭包接收错误说明、等待秒数和次数，累计本次额外等待并把提示转给调用方。
            def notice(message, delay, attempt):
                choice.usage.retries += 1
                choice.usage.wait_s += delay
                choice.on_retry(f"{message} {delay} 秒后重试（{attempt}/3）")
            client.enable_retry(notice)
        # LangChain 在调用开始、结束或报错时通知 Usage。这样调度和工具内的多次生成能汇总到同一统计对象。
        client.callbacks = [choice.usage]
        return client
    return ChatOllama(
        callbacks=[choice.usage] if choice else None,
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        reasoning=reasoning,
        # 连接等待 5 秒，读取时连续 120 秒收不到数据会超时。流式传输期间总耗时仍可能超过 120 秒。
        # 本机回环地址或容器访问宿主机的地址由 utils.config 决定。禁用环境代理，避免本地调用被转发到代理。
        client_kwargs={"timeout": httpx.Timeout(120.0, connect=5.0), "trust_env": False},
        # 上下文窗口与生成上限都以 token 计。达到生成上限可能只得到半份 JSON，任务链还会检查停止原因。
        num_ctx=8192,
        num_predict=1200,
    )


# 工具选择轮允许只有 tool_calls。这个入口供需要文字的分支使用，校验通过也不代表字段完整或证据可靠。
# 从 LangChain 消息取出正文并去掉首尾空白。拒绝非字符串或空白，防止页面把空结果保存为成功快照。
def require_text(result):
    content = result.content
    # or 从左到右短路，非字符串不会执行 strip。抛出后由调用方决定是否重新生成。
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型未返回正文，请缩短输入后重试。")
    return content.strip()
