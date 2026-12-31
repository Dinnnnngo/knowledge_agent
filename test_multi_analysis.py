# unittest 直接调用 multi_analysis。先读消息构造和模型替身，再看双文档、非法输出与长文分批案例。
"""多文档链的无模型回归。使用临时原文和固定的模型 JSON，真实推理另行验证。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.chains import multi_analysis as multi
from src.llm.selection import Selection, use_model


# 将给定结构编码成模型消息，同时指定停止原因，让校验器也能识别长度耗尽等异常。
def message(payload, stop="stop"):
    return AIMessage(content=json.dumps(payload, ensure_ascii=False), response_metadata={"done_reason": stop})


# 把要点正文与片段号序列包装成预算主题的模拟回答。测试可以只替换其中一项来构造反例。
def point(text="文档A预算为八万元，文档B预算为六万元。", ids=(1, 2)):
    return message(dict(points=[dict(topic="预算", text=text, refs=list(ids))]))


class MultiAnalysis(TestCase):
    # 每例新建四份同名材料，以父目录区分来源。仅替换模型工厂，真实规划、校验和格式化仍执行。
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.paths = []
        for index, value in enumerate(["星桥预算为八万元。", "星桥预算为六万元。", "项目尚未立项。", "负责人未确定。"]):
            p = root / str(index) / "预算.md"
            p.parent.mkdir()
            p.write_text(value, encoding="utf8")
            self.paths.append(p)
        self.factory = self.enterContext(patch.object(multi, "get_chat_model"))
        # 定位到 get_chat_model().bind(...).invoke 这条调用链的末端，以便控制每次返回并核对调用记录。
        self.invoke = self.factory.return_value.bind.return_value.invoke

    # 让同名材料持有冲突预算。两种模式都应保留来源和数值，只有对比模式额外检查并排表格。
    def test_two_same_names_and_conflict(self):
        sources = self.paths[:2]
        plan = multi.plan(sources, "local")
        self.factory.assert_not_called()
        self.assertEqual((plan["parts"], plan["calls"]), (2, 1))
        self.invoke.return_value = point()
        for mode in ["joint", "compare"]:
            output = multi.analyze(sources, mode, "核对预算")
            self.assertEqual(output["intent"], mode)
            # call_args 保存最近一次调用，逐层取出位置参数中的消息列表、第二条消息及其中的用户文本。
            self.assertIn("核对预算", self.invoke.call_args.args[0][1][1])
            self.assertIn("八万元", output["answer"])
            self.assertIn("六万元", output["answer"])
            self.assertEqual("| 维度 |" in output["answer"], mode == "compare")
            if mode == "compare":
                self.assertIn("| 星桥预算为八万元。 [片段1] | 星桥预算为六万元。 [片段2] |", output["answer"])
            # * 将两个来源名拆成 assertNotEqual 的两个参数，确认展示名称仍能区分同名文件。
            self.assertNotEqual(*[p["source"] for p in output["passages"]])
            for i, row in enumerate(output["passages"], 1):
                self.assertTrue(row["cited"])
                self.assertEqual(row["text"], sources[i - 1].read_text(encoding="utf8"))
                self.assertIn(f"[片段{i}]", output["answer"])

    # 模拟 PDF 加载器返回从零起算的页码，检查展示时加一，未引用候选仍保留原编号位置。
    def test_pdf_page_and_uncited_candidates(self):
        pdf = self.paths[0].with_suffix(".pdf")
        docs = [[Document(page_content="旧预算为八万元。", metadata={"page": 1}),
                 Document(page_content="背景说明。", metadata={"page": 4})],
                [Document(page_content="新预算为六万元。")]]
        self.invoke.return_value = point(ids=(1, 3))
        with patch.object(multi, "load_document", side_effect=docs):
            rows = multi.analyze([pdf, self.paths[1]], "joint")["passages"]
        self.assertEqual([(row["page"], row["cited"]) for row in rows],
                         [(2, True), (5, False), (None, True)])

    # 各类错误回复均只允许一次修正，连续两次错误应停止，不能把无效结果当成正常回答。
    def test_one_retry_invalid_response(self):
        # Python 中 True 与整数 1 相等，故意把它放进引用列表以检查是否严格校验类型。
        faulty = [point(ids=(1,)), point(ids=(True, 2)), point(ids=(1, 3)), point(ids=(0, 2)),
                  point("周四变更"), point("金额变为九万元"), point("伪造引用[片段5]"),
                  point("文档A预算为六万元，文档B预算为八万元"), point("文档 C 预算为六万元"),
                  point("A预算六万元，B预算八万元。"),
                  message({}, "length"), message([]), AIMessage(content="  ")]
        for value in faulty:
            with self.subTest(answer=value.content):
                # 清零调用历史再按顺序提供坏、好两次响应，避免不同子用例累计次数影响断言。
                self.invoke.reset_mock()
                self.invoke.side_effect = [value, point()]
                self.assertIn("八万元", multi.analyze(self.paths[:2], "joint")["answer"])
                self.assertEqual(self.invoke.call_count, 2)
        self.invoke.side_effect = [point(ids=(1,)), point(ids=(1,))]
        with self.assertRaisesRegex(ValueError, "输出校验失败"):
            multi.analyze(self.paths[:2], "compare")

    # 非法数量、重复文件、超长重点、空文档和总量超限均应在创建模型前被拦截。
    def test_limits_before_model(self):
        for paths in [[], self.paths[:1], self.paths + [self.paths[0]], [self.paths[0]] * 2]:
            with self.assertRaises(multi.AnalysisLimit):
                multi.analyze(paths, "compare")
        for mode, focus in [("qa", ""), ("joint", "好" * 451)]:
            with self.assertRaises(multi.AnalysisLimit):
                multi.analyze(self.paths, mode, focus)
        self.paths[1].write_text("", encoding="utf8")
        with self.assertRaisesRegex(multi.AnalysisLimit, "文档B"):
            multi.analyze(self.paths, "joint")
        for p in self.paths[:2]:
            p.write_text("文" * 16000, encoding="utf8")
        with self.assertRaisesRegex(multi.AnalysisLimit, "合计"):
            multi.analyze(self.paths[:2], "compare")
        # 这里只比较不同提供方的规划预算，没有发送云端请求。最后核对整个测试都未创建模型。
        self.assertEqual(multi.plan(self.paths[:2], "qwen4")["parts"], 2)
        self.factory.assert_not_called()

    # 通过开头和末尾的标记核对长文进入过处理流程，同时检查四份材料的覆盖与实际调用预算。
    def test_long_analysis_preserves_first_and_last(self):
        self.paths[0].write_text("开篇。"+"例。" * 1100 + "末尾。", encoding="utf8")
        info = multi.plan(self.paths, "local")
        self.assertEqual(info["parts"], 5)
        messages = []
        # 接收提示并记录正文。按提示格式区分分批选择与最终综合，前者返回编号，后者返回带引用要点。
        def select(prompt):
            body = prompt[1][1]
            messages.append(body)
            if "片段1（文档A）" in body:
                return point("不同文件提供不同信息。", range(1, body.count("（文档") + 1))
            return message(dict(refs=[1]))
        self.invoke.side_effect = select
        stages = []
        # 将列表的 append 方法作为阶段回调，便于在调用完成后检查最后一步是否提示核对引用。
        with use_model(Selection(on_stage=stages.append)):
            output = multi.analyze(self.paths, "compare")
        self.assertEqual(len(messages), info["calls"])
        self.assertGreater(len(messages), 1)
        self.assertIn("开篇。", messages[0])
        self.assertIn("末尾。", "".join(messages))
        self.assertEqual(len({p["source"] for p in output["passages"]}), 4)
        self.assertIn("核对引用", stages[-1])

    # 在候选筛选阶段连续返回越界编号，断言两次后报错，避免错误引用流入最终生成。
    def test_selection_unknown_quote(self):
        self.paths[0].write_text("星桥" * 900, encoding="utf8")
        self.invoke.return_value = message(dict(refs=[999]))
        with self.assertRaisesRegex(ValueError, "输出校验失败"):
            multi.analyze(self.paths, "joint")
        self.assertEqual(self.invoke.call_count, 2)
