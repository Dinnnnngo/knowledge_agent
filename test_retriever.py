# 历史诊断脚本。观察检索。先看 build_vectorstore，再读 get_retriever 如何把 k 传入检索器。
from src.ingest.loader import load_document
from src.rag.splitter import split_documents
from src.rag.vectorstore import build_vectorstore
from src.rag.retriever import get_retriever


# 直接运行时从固定文件构建库并打印候选原文，无聊天生成步骤。
def main():
    # 从当前工作目录解析旧样例路径。若只想了解 V3 检索，无需为本脚本删除或重置任何历史库。
    file_path = "data/docs/test.txt"
    query = "Uzi在哪个比赛中使用韦鲁斯取得五杀？"
    reset_db = True

    docs = load_document(file_path)
    print("=== 原始文档 ===")
    print("文档数量:", len(docs))

    split_docs = split_documents(docs)
    print("\n=== 切分后 ===")
    print("chunk 数量:", len(split_docs))

    # 默认目标为 data/chroma_db。reset=True 遇到已有目录会被保护性拒绝，网页 QA 则复用应用索引。
    vectordb = build_vectorstore(split_docs, reset = reset_db)
    # 这里的 k 只限制向量候选数。对照 V3 的 library.search，可看到范围过滤、关键词召回和重排所在层次。
    retriever = get_retriever(vectordb, k=4)

    # 问题在检索器内部被向量化。结果是 Document 列表，可先检查答案是否出现在候选中。
    results = retriever.invoke(query)

    print("\n=== 检索参数 ===")
    print("query:", query)
    print("top k:", 4)
    print("结果数量:", len(results))

    print("=== 检索结果 ===")
    for i, doc in enumerate(results, 1):
        print(f"\n--- 结果 {i} ---")
        print("metadata:", doc.metadata)
        print("length:", len(doc.page_content))
        print("content:", doc.page_content[:300])


if __name__ == "__main__":
    main()