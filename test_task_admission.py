# 任务准入单元测试。先读 reply 模拟的消息形状，再看各个用例如何驱动 generate_tasks。
# unittest 使用 @patch 隔离模型工厂，保留真实分句、校验与渲染逻辑。
# 本组只检查单批任务的分类与准入。多批编号是否正确合并，还要对照 test_long_document.py。
import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from src.chains.task_gen import generate_tasks


# 把分类字典列表封装为含 JSON 正文的 AIMessage，供模拟链返回。
def reply(rows):
    return AIMessage(content=json.dumps({"decisions": rows}, ensure_ascii=False))


class TestTaskAdmission(unittest.TestCase):
    # 装饰器将临时替身作为 build 参数传入，方法结束时恢复原工厂。
    @patch("src.chains.task_gen.build_task_gen_chain")
    # 两个编号都必须参与分类，但同一原句渲染为一条当前待办。
    def test_duplicate_passages(self, build):
        rows = [{"source": i, "kind": "当前待办", "priority": "高"} for i in [1, 2]]
        # 第一个 return_value 是工厂返回的链，第二个是链调用后返回的消息。
        build.return_value.invoke.return_value = reply(rows)
        self.assertEqual(generate_tasks("请核对编号。请核对编号。").count("请核对编号。"), 1)

    @patch("src.chains.task_gen.build_task_gen_chain")
    # 分两次返回截断消息和完整背景分类。无当前任务是这里的有效业务结果。
    def test_truncated_then_valid(self, build):
        build.return_value.invoke.side_effect = [
            AIMessage(content='{"decisions":', response_metadata={"done_reason": "length"}),
            reply([{"source": 1, "kind": "背景"}]),
        ]
        self.assertIn("无明确的当前待办", generate_tasks("结算已完成。"))
        # 这里的两次是一次初始生成加一次内容纠正，不涉及网络超时重连。
        self.assertEqual(build.return_value.invoke.call_count, 2)

    @patch("src.chains.task_gen.build_task_gen_chain")
    # 连续返回空数组，与原文编号数量不符。断言异常和次数，防止无限重试。
    def test_missing_decisions_rejected(self, build):
        build.return_value.invoke.return_value = reply([])
        with self.assertRaisesRegex(ValueError, "完整性"):
            generate_tasks("请提交清单。")
        self.assertEqual(build.return_value.invoke.call_count, 2)
