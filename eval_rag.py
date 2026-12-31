# 命令行入口。先从 main 区分基础题与扩展题，再读 evaluate → grade → summarize，分别定位检索、生成和引用问题。
# 两条路径共用 evaluation.dataset 的隔离库，调用真实的 library.search 和 qa.answer_question。
"""在隔离索引中运行固定问题。标准输出为 JSON，进度写入标准错误。"""
import argparse
import json
import re
import sys
from time import perf_counter

from src.chains.qa import answer_question, cited_indices
from src.evaluation.dataset import CASES, DOCUMENTS, demo_library
from src.rag.library import search
from src.utils.config import OLLAMA_EMBED_MODEL, OLLAMA_MODEL


# 按 Case 的人工标注给来源列表和回答打分，返回首次命中位置、引用及答案检查，或无依据题的拒答判定。
def grade(case, sources, answer):
    # 实际编号只在这次检索内有效。先映射回文件，再和人工标注比对。
    indices = cited_indices(answer, len(sources))
    cited = [sources[i - 1] for i in sorted(indices)]
    markers = re.findall(r"\[片段([^\]]*)\]", answer)
    valid = all(marker in {str(i) for i in indices} for marker in markers)
    refused = answer.strip().rstrip("。.") == "根据当前文档内容，无法确定"
    if case.source is None:
        return {"cited": cited, "refusal_ok": refused}
    # index 返回首次出现的零基下标。对外排名从 1 开始，未进入候选记 None，不能当作第零名。
    rank = sources.index(case.source) + 1 if case.source in sources else None
    # 关键词核对是可重跑的代理指标，保留原文供人工检查歧义与否定。
    answer_ok = case.expected in answer and not re.search(r"无法确定|不是|并非|不由", answer)
    return {
        "first_rank": rank,
        "cited": cited,
        "citation_ok": valid and cited == [case.source],
        "answer_ok": answer_ok,
    }


# 逐题实际检索并生成回答，返回带耗时与错误信息的字典。建库由外层统一完成，不计入单题耗时。
def evaluate(case):
    # vars 取得数据类实例的属性字典，浅复制后才添加成绩，避免改写固定样本。
    row = vars(case).copy()
    start = perf_counter()
    try:
        docs = search(case.question)
        row["sources"] = [doc.metadata["source"] for doc in docs]
        generation = perf_counter()
        row["retrieval_s"] = round(generation - start, 3)
        row["answer"] = answer_question(docs, case.question)
        row["generation_s"] = round(perf_counter() - generation, 3)
        row.update(grade(case, row["sources"], row["answer"]))
    except Exception as exc:
        # 生成失败时仍保留检索成绩。异常不能当作无依据题的拒答。
        row["error"] = f"{type(exc).__name__}: {exc}"
        row.update(grade(case, row.get("sources", []), ""))
    row["total_s"] = round(perf_counter() - start, 3)
    return row


# 将评分行按有据和无据分组，返回命中、答案、引用与拒答等计数；换算比例时要用对应组的题数。
def summarize(rows):
    known = [r for r in rows if r["source"] is not None]
    unknown = [r for r in rows if r["source"] is None]
    return {
        "answerable": len(known),
        "hit@1": sum(r["first_rank"] == 1 for r in known),
        "hit@4": sum(r["first_rank"] is not None and r["first_rank"] <= 4 for r in known),
        "answer_matches": sum(r["answer_ok"] for r in known),
        "citation_matches": sum(r["citation_ok"] for r in known),
        "both": sum(r["answer_ok"] and r["citation_ok"] for r in known),
        "unanswerable": len(unknown),
        "refusals": sum(r["refusal_ok"] for r in unknown),
        "errors": sum("error" in r for r in rows),
    }


# 解析命令行参数并输出 JSON，返回供 sys.exit 使用的状态码。扩展模式另由 run_expanded 负责逐题保存。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="运行 30 题并逐题保存 reports/rag_expanded.json")
    parser.add_argument("--resume", action="store_true", help="接续同一题库、模型和代码版本的扩展评测")
    args = parser.parse_args()
    if args.resume and not args.expanded:
        parser.error("--resume 需要 --expanded")
    if args.expanded:
        from src.evaluation.expanded import run_expanded

        try:
            report = run_expanded(args.resume)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(report["counts"]["errors"] > 0)

    start = perf_counter()
    rows = []
    with demo_library():
        build_s = round(perf_counter() - start, 3)
        for i, case in enumerate(CASES, 1):
            row = evaluate(case)
            rows.append(row)
            print(i, row.get("answer", row.get("error")), row["total_s"], file=sys.stderr, flush=True)
    report = {
        "chat": OLLAMA_MODEL, "embedding": OLLAMA_EMBED_MODEL,
        "chunks": len(DOCUMENTS), "build_s": build_s, "cases": rows,
        "counts": summarize(rows), "elapsed_s": round(perf_counter() - start, 3),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # 退出码只反映是否记录到执行错误；即使命中或拒答全部失败，这里仍可能返回 0。
    return int(report["counts"]["errors"] > 0)


if __name__ == "__main__":
    sys.exit(main())
