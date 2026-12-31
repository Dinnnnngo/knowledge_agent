# 历史诊断脚本。观察文档加载与切分。先看 loader.load_document，再对照 splitter.split_documents。
from src.ingest.loader import load_document
from src.rag.splitter import split_documents


# 直接运行时读取样例，向终端打印文档与片段的数量和预览。
def main():
    # 路径相对于启动进程的工作目录。这里直接读取旧样例，并不从工作台上传清单中选文件。
    file_path = "data/docs/test.txt"   # 先放一个测试文档进去

    docs = load_document(file_path)
    print("=== 原始文档 ===")
    print(f"文档数量: {len(docs)}")
    print(f"第一段 metadata: {docs[0].metadata}")
    # [:200] 只限制输出预览长度，后续切分仍接收完整 Document 列表。
    print(f"第一段内容预览: {docs[0].page_content[:200]}")

    # 对照切分前后的对象数量，单个加载单元可形成多段。建库时追加来源和片段编号的步骤在 library.rebuild。
    split_docs = split_documents(docs)
    print("\n=== 切片后 ===")
    print(f"切片数量: {len(split_docs)}")
    print(f"第一个 chunk 长度: {len(split_docs[0].page_content)}")
    print(f"第一个 chunk 预览: {split_docs[0].page_content[:200]}")


if __name__ == "__main__":
    main()