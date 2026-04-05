from src.ingest.loader import load_document
from src.rag.splitter import split_documents
from src.rag.vectorstore import build_vectorstore
from src.rag.retriever import get_retriever


def main():
    file_path = "data/docs/test.txt"
    query = "Uzi在哪个比赛中使用韦鲁斯取得五杀？"
    reset_db = True

    docs = load_document(file_path)
    print("=== 原始文档 ===")
    print("文档数量:", len(docs))

    split_docs = split_documents(docs)
    print("\n=== 切分后 ===")
    print("chunk 数量:", len(split_docs))

    vectordb = build_vectorstore(split_docs, reset = reset_db)
    retriever = get_retriever(vectordb, k=4)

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