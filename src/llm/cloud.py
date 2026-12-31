# model.get_chat_model 在选择云端时构造此适配器。沿 make_cloud_model → _generate → _request → _parse 阅读。
# 外层 LangChain 接收标准消息。与各平台的字段差异集中在本文件，Agent 无须自行解析 HTTP 响应。
"""可选的云端聊天适配器。仅重试单次模型请求，工具执行与步数限制仍在 Agent 循环。"""
import json
import os
import time

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr, SecretStr

MODELS = {"glm": "glm-4.7-flash", "qwen": "qwen3.8-flash", "qwen4": "qwen4-35b-a3b"}
_BEIJING = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
_ENDPOINTS = {
    "glm": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
    "qwen": _BEIJING,
    "qwen4": _BEIJING,
}


# 调用方按这个基类捕获提供方相关的失败，从而统一生成可展示的提示。
class CloudError(RuntimeError):
    """只使用本地定义的提示，避免上游错误回显密钥或请求正文。"""


# 继承让捕获顺序有意义。先按子类判断是否重试，外层仍可以用 CloudError 处理最终失败。
class TransientError(CloudError):
    """仅用于可恢复错误。认证、余额和内容错误不会进入退避循环。"""


# 结合 HTTP 状态与响应字典判断请求是否成功。正常直接返回，失败按能否重试分别抛出两类异常。
def _check_status(response: httpx.Response, data: dict):
    status = response.status_code
    error = data.get("error")
    details = error if isinstance(error, dict) else data
    # 不同服务的余额不足可能表现为 403 或 429，优先识别具体错误码。
    code = str(details.get("code") or details.get("type") or "").lower()
    if status == 401:
        raise CloudError("云端认证失败（401），请检查 API Key。")
    if status == 402 or code in {"1113", "insufficient_quota", "insufficient_balance",
                                 "arrearage", "allocationquota.freetieronly"}:
        raise CloudError("云端余额不足或可用额度已用尽，请检查账户。")
    if status == 403:
        raise CloudError("云端拒绝访问（403），请检查模型权限和账户额度。")
    if status == 429:
        raise TransientError("云端请求受限（429），请检查调用频率和额度，稍后重试。")
    if status in {408, 500, 502, 503, 504}:
        raise TransientError(f"云端服务暂不可用（HTTP {status}）。")
    if not response.is_success or error:
        raise CloudError(f"云端请求失败（HTTP {status}），请检查模型和服务状态。")


# 将平台返回的工具请求列表转成 LangChain 的 id、name、args 三个字段。格式异常会拒绝整批，工具权限由循环另行检查。
def _tool_calls(raw) -> list[dict]:
    calls = []
    ids = set()
    try:
        if not isinstance(raw, list):
            raise ValueError
        for call in raw:
            call_id = call["id"]
            function = call["function"]
            name = function["name"]
            # 平台把参数嵌在 JSON 字符串中，需再解码一次才能取得字典。后面的严格编码检查还会拒绝非有限浮点数。
            args = json.loads(function["arguments"])
            if (call["type"] != "function" or not isinstance(call_id, str)
                    or not call_id.strip() or call_id in ids
                    or not isinstance(name, str) or not name.strip() or not isinstance(args, dict)):
                raise ValueError
            json.dumps(args, allow_nan=False)
            ids.add(call_id)
            calls.append({"id": call_id, "name": name, "args": args})
        return calls
    except (KeyError, TypeError, ValueError, RecursionError):
        raise CloudError("云端工具调用格式无效，请检查工具编号和 JSON 参数。") from None


# 把输入、输出用量映射成框架字段。数据不完整时返回 None，供统计层区分用量未知与真实零消耗。
def _usage(raw):
    if not isinstance(raw, dict):
        return None
    prompt, output = raw.get("prompt_tokens"), raw.get("completion_tokens")
    if not all(type(n) is int and n >= 0 for n in (prompt, output)):
        return None
    total = raw.get("total_tokens")
    return {
        "input_tokens": prompt, "output_tokens": output,
        "total_tokens": total if type(total) is int and total >= 0 else prompt + output,
    }


# 将响应的首个候选封装为 ChatResult。停止原因、消息角色、正文和工具请求必须彼此一致，截断结果不能继续执行。
def _parse(data: dict, model_name: str) -> ChatResult:
    try:
        choice = data["choices"][0]
        reason = choice["finish_reason"]
        if reason == "length":
            raise CloudError("云端输出达到长度上限，结果已截断，请缩短输入或拆分任务。")
        if reason not in ("stop", "tool_calls"):
            raise CloudError("云端未正常完成生成，请检查输入。")
        message = choice["message"]
        if message.get("role") != "assistant":
            raise CloudError("云端消息角色无效，已停止处理。")
        content = message.get("content")
        raw = message.get("tool_calls")
        calls = [] if raw is None else _tool_calls(raw)
        if (reason == "tool_calls") != bool(calls):
            raise CloudError("云端工具调用与结束标志不一致。")
        # 工具请求允许没有自然语言正文，普通回答则必须有非空文字。这也是调用 require_text 前要先判断工具分支的原因。
        if content is None and calls:
            content = ""
        if not isinstance(content, str) or (not calls and not content.strip()):
            raise CloudError("云端未返回有效正文，内容为空或格式错误。")
        answer = AIMessage(
            content=content, tool_calls=calls,
            response_metadata={"done_reason": reason, "model_name": model_name},
            usage_metadata=_usage(data.get("usage")),
        )
        return ChatResult(generations=[ChatGeneration(message=answer)])
    except (IndexError, KeyError, TypeError, AttributeError, ValueError):
        raise CloudError("云端响应格式无效，请检查模型兼容性。") from None


# 继承 BaseChatModel 可复用 invoke 与回调调度。类似 C++ 基类模板方法，定制点是 _generate，Python 在运行时分派。
class _CloudChat(BaseChatModel):
    provider: str
    temperature: float
    _api_key: SecretStr = PrivateAttr()
    _retry_notice = PrivateAttr(default=None)

    # 模型工厂按需注入重试提示函数。这里只保存回调，实际等待发生在 _generate 遇到临时错误时。
    def enable_retry(self, notify):
        self._retry_notice = notify

    # 框架按属性读取适配器类型名，@property 让调用方可以省去括号。
    @property
    def _llm_type(self):
        return "cloud-chat-completions"

    # 返回用于识别模型的公开参数。密钥不能混入可被记录的参数字典。
    @property
    def _identifying_params(self):
        return {"model": MODELS[self.provider], "temperature": self.temperature}

    # 把工具对象转换为平台接受的说明与入参结构，返回绑定参数的可调用对象。实际工具在 Agent 循环执行。
    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    # 框架把消息序列与调用参数传给这个钩子，返回一次生成的 ChatResult。这里请求完整响应，V3 的 SSE 事件由服务层另行发送。
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # 将 LangChain 的工具声明和调用历史映射到 Chat Completions 格式。
        # 工具结果携带 tool_call_id，使模型知道每条结果对应哪个请求。
        body = {
            "model": MODELS[self.provider],
            "messages": convert_to_openai_messages(messages),
            "temperature": self.temperature,
            "stream": False,
        }
        if self.provider == "glm":
            body["thinking"] = {"type": "disabled"}
        else:
            body["enable_thinking"] = False
        # format、tools 和 tool_choice 来自不同调用场景。只有下发工具且提供方为 qwen4 时才转发指定工具的约束。
        if kwargs.get("format") == "json":
            body["response_format"] = {"type": "json_object"}
        if kwargs.get("tools"):
            body["tools"] = kwargs["tools"]
            if self.provider == "qwen4" and kwargs.get("tool_choice"):
                body["tool_choice"] = kwargs["tool_choice"]
        if stop:
            body["stop"] = stop

        # 按调用方显式启用，只重发 HTTP 请求，不重复执行已经成功的工具。
        delays = (12, 25, 50) if self._retry_notice else ()
        # 有三个延迟值时最多尝试四次。同步 sleep 会占用当前工作线程，最后一次失败直接抛出，不再额外等待。
        for attempt in range(len(delays) + 1):
            try:
                return self._request(body)
            except TransientError as exc:
                if attempt == len(delays):
                    raise
                delay = delays[attempt]
                self._retry_notice(str(exc), delay, attempt + 1)
            time.sleep(delay)

    # 按模型选择固定目的地址，提交组装好的请求体。正常返回解析结果，网络与协议问题统一转为不含上游正文的异常。
    def _request(self, body):
        failure = None
        error_type = CloudError
        try:
            # 客户端独立设置连接与读写等超时，禁用环境代理和自动重定向。超时参数不等于整轮对话的时间上限。
            with httpx.Client(timeout=httpx.Timeout(120, connect=5), trust_env=False,
                              follow_redirects=False) as client:
                # 本机 Docker 网络偶发在首次 POST 前断连。只用无凭证、无正文的
                # HEAD 建立同源连接；根路径即使返回 404 也可复用连接，不重发生成请求。
                if self.provider == "qwen4" and os.getenv("KA_QWEN_WARMUP") == "1":
                    try:
                        client.head("https://dashscope.aliyuncs.com/", timeout=5)
                    except httpx.HTTPError:
                        pass  # 预连接失败仍按常规路径尝试一次。
                    client.cookies.clear()
                response = client.post(
                    _ENDPOINTS[self.provider], json=body,
                    headers={"Authorization": "Bearer " + self._api_key.get_secret_value()},
                )
        except httpx.TimeoutException:
            error_type = TransientError
            failure = "云端模型响应超时，请稍后重试。"
        except httpx.NetworkError:
            error_type = TransientError
            failure = "云端连接中断，请检查网络。"
        except (httpx.HTTPError, OSError, ValueError, TypeError):
            failure = "云端连接或请求失败，请检查网络和配置。"
        # 在 except 块外抛出，避免异常上下文保留含认证头的 httpx.Request。
        if failure:
            raise error_type(failure)
        try:
            data = response.json()
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, dict):
            data = {}
        try:
            _check_status(response, data)
            return _parse(data, body["model"])
        except CloudError as exc:
            # 即使内容被截断，提供方仍可能报告了本次调用用量。
            exc.usage = _usage(data.get("usage"))
            raise


# 按提供方、密钥和采样温度创建云聊天对象。这里只检查本地配置，能否实际调用还要等服务返回。
def make_cloud_model(provider: str, api_key: str, temperature: float) -> BaseChatModel:
    if provider not in MODELS:
        raise CloudError("不支持的云端模型提供方。")
    if not isinstance(api_key, str) or not api_key.strip():
        raise CloudError("请先配置所选云端模型的 API Key。")
    # 私有属性不参与模型序列化，也不会进入 LangChain 回调的模型参数。
    model = _CloudChat(provider=provider, temperature=temperature, cache=False)
    model._api_key = SecretStr(api_key.strip())
    return model
