# eval_rag --expanded 与 compare_models 调用 run_expanded。先看题型和 score，再看分阶段检索、生成及 checkpoint。
# 复用 dataset 的临时库、library.search 和 qa.answer_question，保留候选顺序与回答方便复核。
"""第二阶段评测。用固定题库、真实检索顺序及模型原文分别检查召回和生成。"""
import json
import re
import sys
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from src.chains.qa import answer_question, cited_indices
from src.llm.cloud import CloudError
from src.llm.selection import current_selection
from src.evaluation.dataset import CASES, DOCUMENTS, demo_library
from src.rag.library import search
from src.utils.config import OLLAMA_EMBED_MODEL, OLLAMA_MODEL

REPORT = Path(__file__).resolve().parents[2] / "reports" / "rag_expanded.json"


# 冻结题目字段，facts 是可变长度的元组，每一项都是 (来源, 关键词)。空元组代表无依据题。
@dataclass(frozen=True)
class Example:
    kind: str
    question: str
    # 每个二元组把证据文件和必需答案词绑定，便于人工复查跨文件问题。
    facts: tuple[tuple[str, str], ...] = ()


# 星号把原题转换结果逐项展开到新元组中，追加改写、干扰、多来源和拒答题，保留原题相对顺序。
EXPANDED_CASES = (
    *(Example("original", c.question, ((c.source, c.expected),)) if c.source
      else Example("unanswerable", c.question) for c in CASES),
    Example("paraphrase", "星湾的客户想投诉，客服该把记录录到哪里？", (("星湾售后.txt", "青松系统"),)),
    Example("paraphrase", "云川新人参加培训后，签到记录交给什么岗位保管？", (("云川培训.txt", "人事主管"),)),
    Example("paraphrase", "星湾每季清点库存后，盘点表的接收人是什么职位？", (("星湾仓库.txt", "物资专员"),)),
    Example("paraphrase", "在云川，谁负责对退货单进行二次核对？", (("云川退货.txt", "售后主管"),)),
    Example("paraphrase", "星湾买设备一单花了两万元，这笔采购找谁签批？", (("星湾采购审批.txt", "财务主管"),)),
    Example("paraphrase", "星湾采购一笔八千元的办公用品，需要谁批准？", (("星湾采购小额.txt", "部门经理"),)),
    Example("distractor", "云川采购恰好10000元的单子，审批岗位是什么？", (("云川采购审批.txt", "运营总监"),)),
    Example("distractor", "星湾单笔差旅报销10000元，请只回答报销审批人。", (("星湾报销.txt", "总经理"),)),
    Example("distractor", "星湾的退货单复核由哪个岗位负责？只问星湾。", (("星湾退货.txt", "仓储主管"),)),
    Example("distractor", "只查云川仓库制度，季度盘点表交给谁？", (("云川仓库.txt", "库存经理"),)),
    Example("distractor", "只问星湾培训制度，新员工培训签到表由谁保管？", (("星湾培训.txt", "培训专员"),)),
    Example("distractor", "云川的客户投诉应在哪套系统登记？", (("云川售后.txt", "海棠系统"),)),
    Example("multi", "星湾和云川单笔满10000元的采购单分别由谁审批？",
            (("星湾采购审批.txt", "财务主管"), ("云川采购审批.txt", "运营总监"))),
    Example("multi", "星湾采购单低于10000元和满10000元时，分别由谁审批？",
            (("星湾采购小额.txt", "部门经理"), ("星湾采购审批.txt", "财务主管"))),
    Example("multi", "星湾和云川的退货单分别由谁复核？",
            (("星湾退货.txt", "仓储主管"), ("云川退货.txt", "售后主管"))),
    Example("multi", "星湾和云川的季度盘点表分别交给谁？",
            (("星湾仓库.txt", "物资专员"), ("云川仓库.txt", "库存经理"))),
    Example("multi", "星湾和云川的新员工培训签到表分别由谁保管？",
            (("星湾培训.txt", "培训专员"), ("云川培训.txt", "人事主管"))),
    Example("multi", "星湾和云川分别使用哪个系统登记客户投诉？",
            (("星湾售后.txt", "青松系统"), ("云川售后.txt", "海棠系统"))),
    Example("unanswerable", "云川单笔采购金额低于10000元时由谁审批？"),
    Example("unanswerable", "星湾退货单必须在几个工作日内复核？"),
    Example("unanswerable", "云川客户投诉系统的登录网址是什么？"),
    Example("unanswerable", "星湾差旅报销单笔低于10000元时由谁审批？"),
)


# 输入题目标注、实际排序和回答文本，按是否有依据返回不同的评分字段，供 counts 分组汇总。
def score(case, sources, answer):
    """命中任一文件和找齐所有文件分开统计。引用只比较集合，不能证明逐句归属正确。"""
    indices = cited_indices(answer, len(sources))
    cited = [sources[i - 1] for i in sorted(indices)]
    if not case.facts:
        return {"cited": cited, "refusal_ok": answer.strip().rstrip("。.") == "根据当前文档内容，无法确定"}
    required = {name for name, _ in case.facts}
    # 多来源题可能只找回一份依据。first_rank 只关心首次命中，complete@4 还要求所有来源都在前四名。
    ranks = [i for i, name in enumerate(sources, 1) if name in required]
    markers = re.findall(r"\[片段([^\]]*)\]", answer)
    valid = all(m in {str(i) for i in indices} for m in markers)
    return {
        "first_rank": min(ranks, default=None),
        "complete@4": required.issubset(sources[:4]),
        "cited": cited,
        # 引用要求准确覆盖所需文件且无额外来源。关键词同时出现也可能张冠李戴，仍需回看回答。
        "citation_ok": valid and set(cited) == required,
        "answer_ok": all(term in answer for _, term in case.facts)
                     and not re.search(r"无法确定|不是|并非|不由", answer),
    }


# 把每题的布尔结果相加得到题数。both 要求同一题的回答与引用都过关，不能靠两列总数直接推算。
def counts(rows):
    known = [r for r in rows if r["facts"]]
    return {
        "answerable": len(known),
        "hit@1": sum(r["first_rank"] == 1 for r in known),
        "hit@4": sum(r["first_rank"] in (1, 2, 3, 4) for r in known),
        "complete@4": sum(r["complete@4"] for r in known),
        "answer_matches": sum(r["answer_ok"] for r in known),
        "citation_matches": sum(r["citation_ok"] for r in known),
        "both": sum(r["answer_ok"] and r["citation_ok"] for r in known),
        "unanswerable": len(rows) - len(known),
        "refusals": sum(r.get("refusal_ok", False) for r in rows),
        "errors": sum("error" in r for r in rows),
    }


# 分别汇总各阶段实际记录的秒数。检索失败可能没有生成耗时，所以每项单独报告样本数 n。
def timings(rows):
    result = {}
    for key in ("retrieval_s", "generation_s", "total_s"):
        samples = [r[key] for r in rows if key in r]
        if samples:
            result[key] = {"n": len(samples), "sum": round(sum(samples), 3),
                           "median": round(median(samples), 3), "max": max(samples)}
    return result


# 根据当前已完成行就地更新总体、分类和耗时统计，然后发布到 path，供下次续跑使用。
def checkpoint(report, path):
    # 每完成一题就发布一份完整 JSON。先写同目录临时文件，防止中断时损坏已有报告。
    rows = report["cases"]
    report["counts"] = counts(rows)
    report["by_kind"] = {k: counts([r for r in rows if r["kind"] == k])
                         for k in sorted({r["kind"] for r in rows})}
    report["timings"] = timings(rows)
    # complete 仅表示每道题都有记录；发生异常的题也有一行，仍应检查 errors 和各项得分。
    report["complete"] = len(rows) == len(EXPANDED_CASES)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# 接受续跑标志和报告路径，返回完整报告字典。题目、聊天模型和向量模型必须与上次一致。
def run_expanded(resume=False, path=REPORT):
    selection = current_selection()
    model_name = selection.label if selection else OLLAMA_MODEL
    if selection and selection.provider != "local" and path.resolve() == REPORT.resolve():
        raise ValueError("云端评测需要独立报告路径。")
    # 指纹覆盖题库和模型名，未包含源码或提示词；若更换代码，续跑前仍需人工确认版本一致。
    fingerprint = sha256(repr((DOCUMENTS, EXPANDED_CASES, model_name, OLLAMA_EMBED_MODEL)).encode()).hexdigest()
    report = {"chat": model_name, "embedding": OLLAMA_EMBED_MODEL, "fixture": fingerprint,
              "chunks": len(DOCUMENTS), "cases": [], "build_s": 0, "elapsed_s": 0}
    if resume:
        if not path.is_file():
            raise ValueError("未找到已完成题目的报告，请去掉 --resume 从头运行。")
        report = json.loads(path.read_text(encoding="utf-8"))
        # 只接受同序前缀。残缺、手动排序过的报告不能按行数直接续跑。
        questions = [r["question"] for r in report["cases"]]
        if questions != [c.question for c in EXPANDED_CASES[:len(questions)]]:
            raise ValueError("已存题目顺序不一致，请去掉 --resume 重新运行。")
        if report["fixture"] != fingerprint:
            raise ValueError("模型名或题库已变化，请去掉 --resume 重新运行。")
    rows = report["cases"]
    # 切片跳过已落盘的题目，包括已记录为错误的题。中断前仅检索、未写入报告的题仍需重跑。
    pending = EXPANDED_CASES[len(rows):]
    if not pending:
        return report

    start = perf_counter()
    previous = report["elapsed_s"]
    batch = []
    # 短文档全部保存在内存，先连续检索再生成，减少两个本地模型的反复加载。
    with demo_library():
        report["build_s"] = round(report["build_s"] + perf_counter() - start, 3)
        for case in pending:
            # asdict 把数据类转换成可增添成绩字段的字典，保留原始题目对象供 score 判定。
            row = asdict(case)
            docs = []
            tick = perf_counter()
            try:
                docs = search(case.question)
                row["sources"] = [doc.metadata["source"] for doc in docs]
            except Exception as exc:
                row["error"] = f"search: {type(exc).__name__}: {exc}"
            row["retrieval_s"] = round(perf_counter() - tick, 3)
            batch.append((case, row, docs))
            print("检索", len(rows) + len(batch), row["retrieval_s"], file=sys.stderr, flush=True)
    # batch 保留了 Document 对象，生成时即使已离开临时库也不必重新检索或重新编码。
    # 续跑时保留已保存用量。失败或上游未报告用量的请求不推算消耗。
    old_usage = report.get("usage", {})
    for case, row, docs in batch:
        if "error" not in row:
            tick = perf_counter()
            try:
                row["answer"] = answer_question(docs, case.question)
            except CloudError:
                # 认证或额度异常时立即停下，修复后从最后一个完成的题目续跑。
                raise
            except Exception as exc:
                row["error"] = f"generate: {type(exc).__name__}: {exc}"
            row["generation_s"] = round(perf_counter() - tick, 3)
        # 检索成功但生成失败时仍按已有来源计算排名；空回答不会被当成有效拒答。
        row.update(score(case, row.get("sources", []), row.get("answer", "")))
        # 单题总耗时只加检索与生成。整轮 elapsed_s 还包含建库等开销，续跑时另加旧报告中的时间。
        row["total_s"] = round(row["retrieval_s"] + row.get("generation_s", 0), 3)
        rows.append(row)
        report["elapsed_s"] = round(previous + perf_counter() - start, 3)
        if selection:
            report["usage"] = {key: old_usage.get(key, 0) + getattr(selection.usage, key)
                               for key in ("calls", "reported", "input_tokens", "output_tokens", "retries", "wait_s")}
        checkpoint(report, path)
        print("生成", len(rows), row.get("answer", row.get("error")), file=sys.stderr, flush=True)
    return report
