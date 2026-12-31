# 云模型适配器离线测试。先读 CloudTest.setUp 和 respond 如何接管 HTTP 传输，再从提示模板、工具往返读到异常映射。
# 被测对象是 llm.cloud 返回的 LangChain 模型。以下断言验证请求与响应格式，不能证明实际供应商可达。
"""只使用虚构密钥与 httpx.MockTransport，不读取配置文件或访问网络。"""
import json
import os
import traceback
import unittest
from unittest.mock import patch

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from src.llm.cloud import CloudError, MODELS, make_cloud_model


_KEY = "mock-test-key-never-used"


# 将接收单号、固定返回状态的函数注册为演示工具。测试只需要它的参数说明与可预测结果，不连接订单库。
@tool
def lookup(order_id: str) -> str:
    """查询演示单号。"""
    return "已审批"


class Recorder(BaseCallbackHandler):
    # 为每个记录器建立独立列表，分别收集生成开始时的参数和成功结束时的消息。
    def __init__(self):
        self.ends = []
        self.starts = []

    # 框架开始生成时传入模型描述和消息。只保存描述与附加参数，用于检查密钥是否出现在回调元数据中。
    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.starts.append((serialized, kwargs))

    # 从生成结果取第一组首个候选的消息，留给测试核对标准化后的用量字段。
    def on_llm_end(self, response, **kwargs):
        self.ends.append(response.generations[0][0].message)


# 按给定正文、结束原因、工具请求及用量构造 HTTP 成功响应。状态码相同也能模拟正文为空、截断等业务失败。
def completion(content="完成", reason="stop", calls=None, usage=None):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content, "tool_calls": calls},
                     "finish_reason": reason}],
        "usage": usage,
    })


# 生成一条嵌套的函数请求，arguments 保留为字符串，测试可传入非法 JSON 观察解码失败路径。
def invocation(arguments='{"order_id":"PO-0001"}'):
    return {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}


class CloudTest(unittest.TestCase):
    # 默认关闭预连接，逐例重建请求记录和预设回复。替换适配器使用的客户端工厂，清理钩子会在测试结束时撤销替换。
    def setUp(self):
        self.enterContext(patch.dict(os.environ, KA_QWEN_WARMUP="0"))
        self.requests = []
        self.replies = []
        # 先保存原构造器，否则下方替代工厂再次调用已经打补丁的 Client 会递归进入自身。
        real_client = httpx.Client

        # 接收适配器传来的客户端选项，核对重定向、代理和超时后返回使用内存传输的 HTTP 客户端。
        def client(**kwargs):
            self.assertIs(kwargs["follow_redirects"], False)
            self.assertIs(kwargs["trust_env"], False)
            self.assertTrue(all(0 < t <= 120 for t in kwargs["timeout"].as_dict().values()))
            return real_client(transport=httpx.MockTransport(self.respond), **kwargs)

        mock = patch("src.llm.cloud.httpx.Client", side_effect=client)
        mock.start()
        self.addCleanup(mock.stop)

    # MockTransport 把组装好的请求交给此回调。先检查认证头与正文，再按队列顺序返回响应或抛出预设异常。
    def respond(self, request):
        self.requests.append(request)
        if request.method == "HEAD":
            self.assertNotIn("authorization", request.headers)
            self.assertEqual(request.content, b"")
            self.assertEqual(str(request.url), "https://dashscope.aliyuncs.com/")
        else:
            self.assertEqual(request.headers["authorization"], "Bearer " + _KEY)
        self.assertNotIn(_KEY, request.content.decode())
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    # 模拟容器预连接开关，验证只有千问 4 先发无凭证 HEAD，收到的 Cookie 不得带入正式 POST。
    @patch.dict(os.environ, KA_QWEN_WARMUP="1")
    def test_qwen_docker_connection(self):
        self.replies.extend([httpx.Response(404, headers={"Set-Cookie": "example=yes; Path=/"}),
                             completion(), completion()])
        make_cloud_model("qwen4", _KEY, 0.2).invoke("测试")
        make_cloud_model("glm", _KEY, 0.2).invoke("测试")
        self.assertEqual([r.method for r in self.requests], ["HEAD", "POST", "POST"])
        self.assertNotIn("cookie", self.requests[1].headers)

    # 先让预连接超时，再让正式请求断开。请求顺序证明预连接失败仍会尝试生成一次，但不会重发生成请求。
    @patch.dict(os.environ, KA_QWEN_WARMUP="1")
    def test_no_replay_on_disconnect(self):
        self.replies.extend([httpx.ConnectTimeout("test"), httpx.RemoteProtocolError("test")])
        with self.assertRaises(CloudError):
            make_cloud_model("qwen4", _KEY, 0.2).invoke("测试")
        self.assertEqual([r.method for r in self.requests], ["HEAD", "POST"])

    # 逐个平台验证消息角色、思考开关和用量换算，并检查模型打印、序列化和开始回调中没有测试密钥。
    def test_prompt_and_callback(self):
        for provider, model_id, url in [
            ("glm", "glm-4.7-flash", "https://open.bigmodel.cn/api/paas/v4/chat/completions"),
            ("qwen4", "qwen4-35b-a3b", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"),
            ("qwen", "qwen3.8-flash", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"),
        ]:
            with self.subTest(provider=provider):
                model = make_cloud_model(provider, _KEY, 0.2)
                self.assertEqual(MODELS[provider], model_id)
                self.assertNotIn(_KEY, repr(model) + repr(model.model_dump()) + repr(model.to_json()))
                recorder = Recorder()
                self.replies.append(completion(usage={"prompt_tokens": 10, "completion_tokens": 4}))
                prompt = ChatPromptTemplate.from_messages([("system", "总结"), ("human", "{text}")])
                # 竖线调用 LangChain 重载的组合运算，invoke 才填入模板并请求模型。config 中的回调仅观察本次执行。
                result = (prompt | model).invoke({"text": "虚构材料"}, config={"callbacks": [recorder]})
                self.assertEqual(result.content, "完成")
                self.assertEqual(result.response_metadata["done_reason"], "stop")
                self.assertEqual(len(recorder.ends), 1)
                self.assertNotIn(_KEY, repr(recorder.starts))
                self.assertEqual(recorder.ends[0].usage_metadata,
                                 {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14})
                request = self.requests[-1]
                self.assertEqual(request.method, "POST")
                self.assertEqual(str(request.url), url)
                body = json.loads(request.content)
                self.assertEqual(body["model"], model_id)
                self.assertEqual(body["temperature"], 0.2)
                self.assertIs(body["stream"], False)
                self.assertEqual(body["messages"], [{"role": "system", "content": "总结"},
                                                    {"role": "user", "content": "虚构材料"}])
                if provider == "glm":
                    self.assertEqual(body["thinking"], {"type": "disabled"})
                    self.assertNotIn("enable_thinking", body)
                else:
                    self.assertIs(body["enable_thinking"], False)
                    self.assertNotIn("thinking", body)

    # 核对链上绑定的 JSON 格式能进入请求体，未报告用量时保留 None，避免混同零消耗。
    def test_json(self):
        self.replies.append(completion('{"tasks":[]}'))
        model = make_cloud_model("glm", _KEY, 0).bind(format="json")
        answer = model.invoke("返回 JSON")
        self.assertEqual(json.loads(answer.content), {"tasks": []})
        self.assertIsNone(answer.usage_metadata)
        self.assertEqual(json.loads(self.requests[-1].content)["response_format"], {"type": "json_object"})

    # 手动串起模型请求、工具执行与结果回传。第二次请求中两处编号必须一致，模型才能关联具体工具结果。
    def test_tool_roundtrip(self):
        self.replies.extend([completion(None, "tool_calls", [invocation()]), completion("已审批")])
        bound = make_cloud_model("qwen", _KEY, 0).bind_tools([lookup])
        user = HumanMessage(content="查 PO-0001")
        ai = bound.invoke([user])
        self.assertEqual(ai.response_metadata["done_reason"], "tool_calls")
        # 左边的逗号要求列表恰好有一个元素，漏掉或多出请求都会触发解包错误。
        call, = ai.tool_calls
        self.assertEqual(call["args"], {"order_id": "PO-0001"})
        self.assertEqual(call["name"], "lookup")
        result = ToolMessage(content=lookup.invoke(call["args"]), tool_call_id=call["id"], name=call["name"])
        answer = bound.invoke([user, ai, result])
        self.assertEqual(answer.content, "已审批")
        body = json.loads(self.requests[-1].content)
        self.assertEqual(body["tools"][0]["function"]["name"], "lookup")
        self.assertEqual(body["messages"][1]["tool_calls"][0]["id"], "t1")
        self.assertEqual(body["messages"][2]["role"], "tool")
        self.assertEqual(body["messages"][2]["tool_call_id"], "t1")
        self.assertEqual(body["messages"][2]["content"], "已审批")

    # 直接构造未启用重试的模型，逐项模拟状态码、网络和输出错误。核对用户提示、异常链及请求次数，避免泄露或重放。
    def test_safe_failure_no_retry(self):
        model = make_cloud_model("glm", _KEY, 0)
        for response, expected in [
            (httpx.Response(401, text=_KEY), "401"),
            (httpx.Response(403, text=_KEY), "403"),
            (httpx.Response(429, text=_KEY), "429"),
            (httpx.Response(429, json={"error": {"code": "1113", "message": _KEY}}), "余额"),
            (httpx.Response(403, json={"error": {"code": "insufficient_quota"}}), "额度"),
            (httpx.Response(307, headers={"Location": "https://example.invalid"}), "307"),
            (httpx.Response(200, text=_KEY), "格式"),
            (httpx.ReadTimeout(_KEY), "超时"),
            (httpx.ConnectError(_KEY), "连接"),
            (completion("  "), "为空"),
            (completion(_KEY, "length"), "截断"),
            (completion(None, "tool_calls", []), "工具"),
            (completion(None, "stop", [invocation()]), "工具"),
            (httpx.Response(200, json={"choices":[{"finish_reason":"stop","message":{
                "role":"user","content":"不要执行"}}]}), "角色"),
            (completion("正常文本", "stop", {}), "工具"),
            (completion(None, "tool_calls", [invocation(_KEY)]), "工具"),
            (completion(None, "tool_calls", [invocation("[]")]), "工具"),
            (completion(None, "tool_calls", [invocation(), invocation()]), "工具"),
        ]:
            with self.subTest(expected=expected):
                self.replies.append(response)
                count = len(self.requests)
                with self.assertRaisesRegex(CloudError, expected) as caught:
                    model.invoke("模拟请求")
                # 只查错误提示会漏掉堆栈里附带的上游异常。这里还把异常格式化后查找预埋的假密钥。
                self.assertNotIn(_KEY, "".join(traceback.format_exception(caught.exception)))
                if isinstance(response, Exception):
                    self.assertIsNone(caught.exception.__context__)
                self.assertEqual(len(self.requests), count + 1)

    # 未知平台或空密钥必须在工厂内失败，最后检查请求队列为空，防止无效配置进入 HTTP 层。
    def test_invalid_configuration(self):
        for provider, key in [("other", _KEY), ("glm", "   ")]:
            with self.assertRaises(CloudError):
                make_cloud_model(provider, key, 0)
        self.assertFalse(self.requests)


if __name__ == "__main__":
    unittest.main()
