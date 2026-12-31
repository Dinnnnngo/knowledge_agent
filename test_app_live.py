# 四路文档图的真实集成入口。先看临时文档和 library.rebuild，再跟到图节点。此脚本不经过 V3 HTTP 接口。
# 依赖本机 Ollama。assert 会被 python -O 禁用，验收时使用常规解释器。
from tempfile import TemporaryDirectory
from pathlib import Path
from src.chains.qa import cited_indices
from src.rag import library
from src.graph.workflow import build_workflow


# 从固定样例生成临时库，检查工作流返回的状态。成功时打印摘要，异常向脚本调用方传播。
def main():
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        # 直接改模块变量只适合这里的独立进程。若在同一进程复用，退出 with 后也不会自动还原 ROOT。
        library.ROOT = Path(folder)
        a = library.save_upload("delivery.txt", "项目组周五提交验收报告，测试负责人尚未确定。".encode())
        b = library.save_upload("budget.md", "培训预算为八万元。".encode())
        library.rebuild([a, b])
        workflow = build_workflow()
        for mode in ("qa", "summary", "task", "risk"):
            # 显式 intent 优先于问题中的词。QA 查整个索引，另三路分析 a 指向的文件。
            state = workflow.invoke(dict(intent=mode, file_path=str(a), user_query="培训预算是多少？"))
            print(mode, len(state["result"]), state["result"][:300], flush=True)
            # 四路共用非空断言。下方检查的是特定样例的事实和结构，不覆盖跨文档联合分析。
            assert state["result"].strip()
            if mode == "qa":
                docs = state["retrieved_docs"]
                cited = cited_indices(state["result"], len(docs))
                # 引用号从 1 起算。至少一个引用须指向预算文件，下一条断言再核对金额。
                assert any(docs[i - 1].metadata["source"] == "budget.md" for i in cited)
                assert any(amount in state["result"] for amount in ("八万", "8万", "80000", "80,000"))
            # 逐项排除改变期限的常见写法。仅查到“周五”也会匹配“周五前”。
            if mode in {"summary", "task"}:
                assert "周五" in state["result"]
                assert all(term not in state["result"] for term in ("本周五", "周五前", "周五之前"))
            # 关键词检查覆盖结构，风险推断是否有依据仍需对照原文。
            if mode == "risk":
                assert all(term in state["result"] for term in ("原文依据", "影响", "信息缺口", "建议"))


if __name__ == "__main__":
    main()
