# 先读八题基准中的 grade 与 summarize，再读扩展集的 score 和断点续跑。这里验证计分逻辑，不产出真实模型分数。
"""离线验证指标口径。用模拟候选和回答让每个失败都可复现。"""
import unittest
from unittest.mock import patch

from eval_rag import evaluate, grade, summarize
from src.evaluation.dataset import CASES, DOCUMENTS


class TestEvaluation(unittest.TestCase):
    # 核实固定语料数量、可回答题的标准事实及无答案题的空来源标签。
    def test_fixture(self):
        self.assertGreaterEqual(len(set(DOCUMENTS.values())), 12)
        self.assertEqual(len(CASES), 8)
        for case in CASES[:6]:
            self.assertIn(case.expected, DOCUMENTS[case.source])
        self.assertTrue(all(c.source is None for c in CASES[6:]))

    # 刻意安排答对但引错、引对但答错两种结果，检查首次命中名次、答案和引用各自评分。
    def test_rank_answer_and_citation_are_independent(self):
        case = CASES[0]
        sources = ["其他.txt", case.source]
        row = grade(case, sources, "财务主管。[片段1]")
        self.assertEqual(row["first_rank"], 2)
        self.assertTrue(row["answer_ok"])
        self.assertFalse(row["citation_ok"])
        self.assertFalse(grade(case, sources, "财务主管。[片段2][片段9]")["citation_ok"])
        wrong = grade(case, sources, "部门经理。[片段2]")
        self.assertTrue(wrong["citation_ok"])
        self.assertFalse(wrong["answer_ok"])
        self.assertIsNone(grade(case, [], "")["first_rank"])

    # 将有答案题与无答案题混合汇总。命中看可回答题，拒答单独计数。
    def test_denominators(self):
        known, unknown = CASES[0], CASES[-1]
        rows = [
            dict(vars(known), **grade(known, ["A", "B", "C", known.source], "财务主管。[片段4]")),
            dict(vars(unknown), **grade(unknown, [], "根据当前文档内容，无法确定。")),
        ]
        counts = summarize(rows)
        self.assertEqual((counts["answerable"], counts["hit@1"], counts["hit@4"]), (1, 0, 1))
        self.assertEqual(counts["both"], 1)
        self.assertEqual(counts["refusals"], 1)
        self.assertFalse(grade(unknown, [], "根据当前文档内容，无法确定。[片段1]")["refusal_ok"])

    # 强制检索超时。即使题目本来没有答案，执行错误也不能算正确拒答。
    @patch("eval_rag.search", side_effect=TimeoutError("offline"))
    def test_error_is_not_refusal(self, search):
        row = evaluate(CASES[-1])
        self.assertFalse(row["refusal_ok"])
        self.assertEqual(summarize([row])["errors"], 1)


class TestExpanded(unittest.TestCase):
    # 核对扩展集的题目唯一性、前八题顺序、类型分布，以及每个标注事实能否在来源中找到。
    def test_fixed_corpus_and_labels(self):
        from collections import Counter
        from src.evaluation.expanded import EXPANDED_CASES

        self.assertEqual(len({c.question for c in EXPANDED_CASES}), 30)
        self.assertEqual([c.question for c in EXPANDED_CASES[:8]], [c.question for c in CASES])
        self.assertEqual(Counter(c.kind for c in EXPANDED_CASES),
                         dict(original=6, paraphrase=6, distractor=6, multi=6, unanswerable=6))
        # 两个 for 先遍历题目再遍历题内事实。集合消去重复文件名，用于检查整个语料是否都被覆盖。
        self.assertEqual({name for c in EXPANDED_CASES for name, _ in c.facts}, set(DOCUMENTS))
        for case in EXPANDED_CASES:
            expected = {"multi": 2, "unanswerable": 0}.get(case.kind, 1)
            self.assertEqual(len({source for source, _ in case.facts}), expected)
            for source, text in case.facts:
                self.assertIn(text, DOCUMENTS[source])

    # 用同一多来源题调整候选与引用，分开检查命中一份、证据齐全和生成正确。
    def test_partial_evidence_vs_answer_and_citation(self):
        from src.evaluation.expanded import EXPANDED_CASES, counts, score

        case = next(c for c in EXPANDED_CASES if c.kind == "multi")
        (left, first), (right, second) = case.facts
        sources = ["干扰", right, left]
        answer = f"{first}[片段3]，{second}[片段2]。"
        both = score(case, sources, answer)
        self.assertEqual(both["first_rank"], 2)
        self.assertTrue(both["complete@4"] and both["citation_ok"] and both["answer_ok"])
        for extra in ["[片段4]", "[片段1]", "[片段0]", "[片段a]"]:
            self.assertFalse(score(case, sources, answer + extra)["citation_ok"])
        incomplete = score(case, sources[:2], f"{second}[片段2]。")
        self.assertFalse(incomplete["complete@4"])
        self.assertFalse(incomplete["answer_ok"])
        self.assertFalse(incomplete["citation_ok"])
        # 刻意构造未检索到却写对事实的答案，检查答案命中不会替代引用校验。
        missed = score(case, ["干扰"], f"{first}，{second}。")
        self.assertIsNone(missed["first_rank"])
        self.assertTrue(missed["answer_ok"])
        self.assertFalse(missed["citation_ok"])
        rows = [dict(vars(case), **result) for result in (both, incomplete, missed)]
        self.assertEqual(counts(rows), {
            "answerable": 3, "hit@1": 0, "hit@4": 2, "complete@4": 1,
            "answer_matches": 2, "citation_matches": 1, "both": 1,
            "unanswerable": 0, "refusals": 0, "errors": 0,
        })

    # 无答案题只接受规定的无引用拒答，附加猜测或虚构片段均不能得分。
    def test_refusal_requires_standard_uncited_text(self):
        from src.evaluation.expanded import EXPANDED_CASES, score

        case = EXPANDED_CASES[-1]
        text = "根据当前文档内容，无法确定。"
        self.assertTrue(score(case, [], text)["refusal_ok"])
        for wrong in ("", text + "[片段1]", "猜测是主管", "根据当前文档内容，无法确定，但可能是总经理。"):
            self.assertFalse(score(case, [], wrong)["refusal_ok"])

    # 临时报告模拟中断、恢复和阶段失败，核对题序与模型一致性以及各阶段计时的样本数。
    def test_resume_isolated_and_stage_failures(self):
        import json
        from contextlib import nullcontext
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from src.evaluation import expanded as ex

        cases = (ex.EXPANDED_CASES[0], ex.EXPANDED_CASES[1], ex.EXPANDED_CASES[-1])
        source, term = cases[0].facts[0]
        docs = [SimpleNamespace(metadata={"source": source})]
        with (
            TemporaryDirectory() as folder,
            patch.object(ex, "EXPANDED_CASES", cases),
            patch.object(ex, "demo_library", side_effect=nullcontext) as library,
            patch.object(ex, "search", side_effect=[docs, docs, docs, docs, TimeoutError("search")]) as search,
            patch.object(ex, "answer_question", side_effect=[term + "[片段1]", KeyboardInterrupt,
                                                             TimeoutError("generate")]) as generate,
            patch("sys.stderr"),
        ):
            path = Path(folder) / "report.json"
            with self.assertRaisesRegex(ValueError, "未找到"):
                ex.run_expanded(True, path)
            # 主动模拟用户中断，重读文件验证已经完成的题确实保存到了磁盘。
            with self.assertRaises(KeyboardInterrupt):
                ex.run_expanded(path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(saved["complete"])
            self.assertEqual(len(saved["cases"]), 1)
            with patch.object(ex, "OLLAMA_MODEL", "changed"), self.assertRaises(ValueError):
                ex.run_expanded(True, path)
            report = ex.run_expanded(True, path)
            self.assertTrue(report["complete"])
            self.assertEqual(report["counts"]["both"], 1)
            self.assertEqual(report["counts"]["refusals"], 0)
            self.assertEqual(report["counts"]["errors"], 2)
            # 检索失败的题未进入生成阶段，因此两组耗时的样本量可以不同。
            self.assertEqual(report["timings"]["generation_s"]["n"], 2)
            self.assertEqual(report["timings"]["retrieval_s"]["n"], 3)
            self.assertIn("generate:", report["cases"][1]["error"])
            self.assertIn("search:", report["cases"][2]["error"])
            self.assertEqual(ex.run_expanded(True, path)["counts"], report["counts"])
            report["cases"].reverse()
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "顺序"):
                ex.run_expanded(True, path)
            self.assertEqual((library.call_count, search.call_count, generate.call_count), (2, 5, 3))
