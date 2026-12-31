# 先读 call 和 scripted 如何构造模型行为，再跟随 run_agent 检查工具回传及循环停止条件。此处不验证模型自主选工具的能力。
"""只模拟聊天消息与制度候选。订单查询、工具分派及 ToolMessage 回传均走真实代码。"""
import json
import unittest

import httpx
from contextlib import nullcontext
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from src.agent.loop import run_agent
from src.agent.tools import lookup_purchase_order
from src.evaluation.dataset import DOCUMENTS


# 将名称、调用 ID 和关键字参数组装成 LangChain 工具调用字典。ID 关联请求与回复，不能用工具名代替。
def call(name="lookup_purchase_order", identifier="order-1", **args):
    return {"id": identifier, "name": name, "args": args}


# 把可变数量的回复或异常包装成模型替身，同时收集每次 invoke 看到的历史。
def scripted(*replies):
    # 下一轮会给列表追加消息。保存快照才能验证每次 invoke 当时看见的证据。
    model = Mock()
    model.history = []
    responses = iter(replies)

    # 从闭包中的迭代器逐项取回复。浅复制保留当时的消息序列，内部的消息对象仍然共享。
    def respond(messages):
        model.history.append(list(messages))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    # 配置的是绑定工具后返回对象的 invoke。只替换 model.invoke 就拦不到这条调用路径。
    model.bind_tools.return_value.invoke.side_effect = respond
    return model


class TestPurchaseOrder(unittest.TestCase):
    # 验证查单返回结构，修改上次结果后再次查询，检查调用方不能借返回对象改写订单。
    def test_query_is_read_only(self):
        result = lookup_purchase_order.invoke({"order_id": " po-1001 "})
        self.assertEqual(result, {"order_id": "PO-1001", "amount_yuan": 12800, "status": "待审批"})
        result["amount_yuan"] = 0
        self.assertEqual(lookup_purchase_order.invoke({"order_id": "PO-1001"})["amount_yuan"], 12800)

    # 区分工具约定的业务错误与参数模式校验抛出的异常，二者在不同层出现。
    def test_missing_invalid_and_unknown(self):
        for args, error in [({}, "missing_order_id"), ({"order_id": " "}, "missing_order_id"),
                            ({"order_id": "PO-12"}, "invalid_order_id"),
                            ({"order_id": "PO-9999"}, "not_found")]:
            with self.subTest(args=args):
                self.assertEqual(lookup_purchase_order.invoke(args)["error"], error)
        for args in [{"order_id": 1001}, {"order_id": "PO-1001", "status": "批准"}]:
            with self.assertRaises(ValidationError):
                lookup_purchase_order.invoke(args)


class TestAgentLoop(unittest.TestCase):
    # 先查单再查制度，第三次调用模型形成最终回答。叠放的 patch 从下往上注入 search、demo。
    @patch("src.agent.loop.demo_library", return_value=nullcontext())
    @patch("src.agent.tools.library.search")
    def test_two_rounds_and_correlated_results(self, search, demo):
        source = "星湾采购审批.txt"
        search.return_value = [Document(page_content=DOCUMENTS[source], metadata={"source": source})]
        model = scripted(
            AIMessage(content="", tool_calls=[call(order_id="PO-1001")]),
            AIMessage(content="", tool_calls=[call("search_policy", "rule-1", query="星湾采购审批")]),
            AIMessage(content="12800 元，待审批，由财务主管审批，依据星湾采购审批.txt。"),
        )
        result = run_agent("PO-1001 由谁审批？", model=model)
        self.assertEqual((result.reason, result.steps), ("final", 3))
        self.assertIn("财务主管", result.answer)
        self.assertEqual([e["tool_call_id"] for e in result.trace], ["order-1", "rule-1"])
        self.assertEqual({t.name for t in model.bind_tools.call_args.args[0]},
                         {"lookup_purchase_order", "search_policy"})
        order_msg = model.history[1][-1]
        # 每条 ToolMessage 必须带回原调用 ID。只比较答案文本无法发现结果配错请求。
        self.assertIsInstance(order_msg, ToolMessage)
        self.assertEqual(order_msg.tool_call_id, "order-1")
        self.assertEqual(json.loads(order_msg.content)["amount_yuan"], 12800)
        rule_msg = model.history[2][-1]
        self.assertEqual(rule_msg.tool_call_id, "rule-1")
        self.assertEqual(json.loads(rule_msg.content)["passages"][0]["source"], source)
        search.assert_called_once_with("星湾采购审批")
        demo.assert_called_once_with()

    # 故意发出错误调用，确认错误状态会交还模型，且失败不会意外构建演示库。
    @patch("src.agent.loop.demo_library")
    def test_tool_errors_return_to_model(self, demo):
        for question, request, code in [
            ("查单", call(), "missing_order_id"),
            ("查单", call(order_id="PO-1001"), "unconfirmed_id"),
            ("查 PO-9999", call(order_id="PO-9999"), "not_found"),
            ("查单", call(order_id=1001), "invalid_arguments"),
            ("查单", call("approve"), "unknown_tool"),
            ("查制度", call("search_policy", query=" "), "invalid_query"),
        ]:
            with self.subTest(code=code):
                model = scripted(AIMessage(content="", tool_calls=[request]), AIMessage(content="请核实。"))
                result = run_agent(question, model=model)
                self.assertEqual(result.trace[0]["result"]["error"], code)
                self.assertEqual(model.history[-1][-1].status, "error")
        demo.assert_not_called()

    # 制度检索超时不应抹掉上一轮订单证据，错误回复仍要关联第二次请求。
    @patch("src.agent.loop.demo_library", return_value=nullcontext())
    @patch("src.agent.tools.library.search", side_effect=TimeoutError)
    def test_timeout_preserves_order_and_returns_error(self, search, demo):
        model = scripted(
            AIMessage(content="", tool_calls=[call(order_id="PO-1001")]),
            AIMessage(content="", tool_calls=[call("search_policy", "rule-2", query="星湾采购审批")]),
            AIMessage(content="订单待审批，制度查询超时，无法确定审批人。"),
        )
        result = run_agent("PO-1001 由谁审批？", model=model)
        self.assertEqual(result.trace[0]["result"]["amount_yuan"], 12800)
        self.assertEqual(result.trace[1]["result"]["error"], "tool_timeout")
        self.assertEqual(model.history[-1][-1].tool_call_id, "rule-2")
        self.assertEqual(model.history[-1][-1].status, "error")

    # 用持续请求工具的模型验证步数上限，分别检查调用模型的轮次和实际执行工具的数量。
    def test_bound_model_steps(self):
        model = scripted(
            AIMessage(content="", tool_calls=[call(order_id="PO-1001")]),
            AIMessage(content="", tool_calls=[call(identifier="order-2", order_id="PO-1002")]),
        )
        result = run_agent("查 PO-1001 和 PO-1002", model=model, max_steps=2)
        self.assertEqual((result.reason, len(result.trace), len(model.history)), ("step_limit", 2, 2))

    # 一轮可带多个请求。整批超出预算就拒绝，避免只执行前半批。
    def test_parallel_batch_over_budget(self):
        calls = [call(identifier=str(i), order_id="PO-1001") for i in range(3)]
        result = run_agent("查 PO-1001", model=scripted(AIMessage(content="", tool_calls=calls)), max_steps=2)
        self.assertEqual((result.reason, result.trace), ("tool_limit", []))

    # 把无法解析的调用、直接回答、空白回复和调用方传错参数分开验证。
    def test_invalid_or_absent_calls(self):
        same = call(order_id="PO-1001")
        model = scripted(AIMessage(content="", tool_calls=[same, same]))
        self.assertEqual(run_agent("查 PO-1001", model=model).reason, "invalid_output")
        self.assertEqual(run_agent("查单", model=scripted(AIMessage(content="请提供单号"))).reason, "no_tool_call")
        self.assertEqual(run_agent("查单", model=scripted(AIMessage(content=" "))).reason, "invalid_output")
        for steps in (0, 13, True, 1.5, "6"):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                run_agent("查单", model=scripted(), max_steps=steps)
        for question in (" ", None, 1):
            with self.subTest(question=question), self.assertRaises(ValueError):
                run_agent(question, model=scripted())

    # 比较跨轮重复和同批重复，检查终止前真正执行过的工具才进入事件列表。
    def test_repeat_across_rounds_and_in_batch(self):
        first = call(order_id="PO-1001")
        second = call(identifier="new", order_id=" po-1001  ")
        model = scripted(AIMessage(content="", tool_calls=[first]), AIMessage(content="", tool_calls=[second]))
        events = []
        result = run_agent("查 PO-1001", model=model, on_event=events.append)
        self.assertEqual((result.reason, result.steps, len(events)), ("repeated_call", 2, 1))
        self.assertEqual(result.trace, events)
        model = scripted(AIMessage(content="", tool_calls=[first, second]))
        result = run_agent("查 PO-1001", model=model)
        self.assertEqual((result.reason, result.trace), ("repeated_call", []))

    # 注入独立检索函数，验证默认路径未触发，回调事件和最终轨迹一致且计时可解释。
    @patch("src.agent.loop.demo_library")
    @patch("src.agent.tools.library.search")
    def test_isolated_policy_search_events_and_timing(self, default_search, demo):
        source = "星湾采购小额.txt"
        search = Mock(return_value=[Document(page_content=DOCUMENTS[source], metadata={"source": source})])
        model = scripted(AIMessage(content="", tool_calls=[
            call(order_id="PO-1002"), call("search_policy", "rule", query=" 星湾采购小额 "),
        ]), AIMessage(content="3800 元，已完成，由部门经理审批。"))
        events = []
        result = run_agent("查 PO-1002 和审批人", model=model, policy_search=search, on_event=events.append)
        search.assert_called_once_with("星湾采购小额")
        demo.assert_not_called()
        default_search.assert_not_called()
        self.assertEqual(result.reason, "final")
        self.assertEqual(result.trace, events)
        self.assertEqual(events[1]["result"]["passages"][0]["source"], source)
        self.assertEqual(events[0]["result"]["status"], "已完成")
        self.assertTrue(all(e["elapsed_s"] >= 0 for e in events))
        self.assertGreaterEqual(result.model_s, 0)
        self.assertGreaterEqual(result.elapsed_s, result.model_s + sum(e["elapsed_s"] for e in events))
        events[0]["result"].clear()
        self.assertEqual(result.trace[0]["result"]["amount_yuan"], 3800)

    # 独立制度库出错时不能切换到其他数据源，也不能将内部异常详情交给模型。
    @patch("src.agent.loop.demo_library")
    @patch("src.agent.tools.library.search")
    def test_failed_isolated_search_does_not_fall_back(self, default_search, demo):
        for failure, code in [(httpx.ReadTimeout("timeout"), "tool_timeout"),
                              (OSError("offline"), "tool_unavailable"),
                              (RuntimeError("private"), "tool_error"), (None, "no_evidence")]:
            with self.subTest(code=code):
                search = Mock(side_effect=failure, return_value=[])
                model = scripted(AIMessage(content="", tool_calls=[
                    call(order_id="PO-1001"), call("search_policy", "rule", query="采购"),
                ]), AIMessage(content="无法判断审批人。"))
                events = []
                result = run_agent("PO-1001 谁审批", model=model, policy_search=search, on_event=events.append)
                self.assertEqual(result.trace[0]["result"]["amount_yuan"], 12800)
                self.assertEqual(events[1]["result"]["error"], code)
                self.assertEqual(model.history[-1][-1].status, "error")
                self.assertNotIn("private", model.history[-1][-1].content)
        demo.assert_not_called()
        default_search.assert_not_called()

    # 模型生成的查询同样要校验。检查无效输入在进入检索函数前被拒绝。
    def test_untrusted_search_arguments(self):
        search = Mock()
        for args, code in [({"query": "a" * 501}, "invalid_query"),
                           ({"query": "采购", "path": "test"}, "invalid_arguments")]:
            model = scripted(AIMessage(content="", tool_calls=[call("search_policy", **args)]),
                             AIMessage(content="缺少证据。"))
            result = run_agent("查审批", model=model, policy_search=search)
            self.assertEqual(result.trace[0]["result"]["error"], code)
        search.assert_not_called()

    # 已成功查单后再让模型失败，检查系统仍保留可核实的订单事实并隐藏内部错误信息。
    def test_failed_model_keeps_completed_order(self):
        for response, code in [(TimeoutError(), "model_timeout"),
                               (RuntimeError("private"), "model_error"),
                               (AIMessage(content=" "), "invalid_output"),
                               (AIMessage(content="截断", response_metadata={"done_reason": "length"}),
                                "invalid_output")]:
            with self.subTest(code=code):
                model = scripted(AIMessage(content="", tool_calls=[call(order_id="PO-1001")]), response)
                result = run_agent("PO-1001 状态", model=model)
                self.assertEqual((result.reason, result.steps), (code, 2))
                self.assertEqual(result.trace[0]["result"]["status"], "待审批")
                self.assertNotIn("private", result.answer)
                self.assertGreaterEqual(result.elapsed_s, result.model_s)

    # 模拟模型缺少工具能力，核对停止原因和空轨迹，避免把绑定失败算成一次有效执行。
    def test_unsupported_model(self):
        model = Mock()
        model.bind_tools.side_effect = NotImplementedError()
        result = run_agent("查询采购单", model=model)
        self.assertEqual((result.reason, result.steps, result.trace), ("model_error", 0, []))
