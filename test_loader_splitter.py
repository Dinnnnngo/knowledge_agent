from src.ingest.loader import load_document
from src.rag.splitter import split_documents


def main():
    file_path = "data/docs/test.txt"   # 先放一个测试文档进去

    docs = load_document(file_path)
    print("=== 原始文档 ===")
    print(f"文档数量: {len(docs)}")
    print(f"第一段 metadata: {docs[0].metadata}")
    print(f"第一段内容预览: {docs[0].page_content[:200]}")

    split_docs = split_documents(docs)
    print("\n=== 切片后 ===")
    print(f"切片数量: {len(split_docs)}")
    print(f"第一个 chunk 长度: {len(split_docs[0].page_content)}")
    print(f"第一个 chunk 预览: {split_docs[0].page_content[:200]}")


if __name__ == "__main__":
    main()