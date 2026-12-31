# 历史诊断脚本。单文档问答。依次读加载切分、建库与 Retriever、answer_question 的可选返回字段。
from src.ingest.loader import load_document
from src.rag.splitter import split_documents
from src.rag.vectorstore import build_vectorstore
from src.rag.retriever import get_retriever
from src.chains.qa import answer_question


# 直接运行时把固定问题、参数、证据和回答输出到终端，便于区分检索偏差与生成偏差。
def main():
    # 固定样例路径依赖启动目录。此脚本会尝试写入另一个持久化目录，不适合作为只读查库命令。
    file_path = "data/docs/test.txt"
    question = "Uzi在哪个比赛中使用韦鲁斯取得五杀？"
    chunk_size = 500
    chunk_overlap = 70
    top_k = 3
    reset_db = True
    persist_directory = "data/chroma_db_test_qa"
    print("=== 测试配置 ===")
    print("file_path:", file_path)
    print("question:", question)
    print("chunk_size:", chunk_size)
    print("chunk_overlap:", chunk_overlap)
    print("top_k:", top_k)
    print("reset_db:", reset_db)
    print("persist_directory:", persist_directory)

    docs = load_document(file_path)
    split_docs = split_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    
    print("\n=== 文档处理 ===")
    print("原始文档数:", len(docs))
    print("切分后 chunk 数:", len(split_docs))
    print("第一个 chunk 长度:", len(split_docs[0].page_content))
    print("第一个 chunk 预览:", split_docs[0].page_content[:200])

    # 历史目录已存在且 reset=True 时会触发 FileExistsError。网页查询走 library.search 复用活动版本。
    vectordb = build_vectorstore(
        split_docs,
        persist_directory=persist_directory,
        reset=reset_db,
    )
    retriever = get_retriever(vectordb, k=top_k)
    # 这里直接使用向量检索器。V3 的关键词召回、名次融合与重排由 library.search 组织，不能用本例衡量。
    retrieved_docs = retriever.invoke(question)

    print("\n=== 检索结果概览 ===")
    print("检索结果数:", len(retrieved_docs))

    print("\n=== 检索到的片段 ===")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n--- 片段 {i} ---")
        print("metadata:", doc.metadata)
        print("length:", len(doc.page_content))
        print("content preview:", doc.page_content[:300])

    return_context = True
    return_sources = False

    # 先记录候选，再把同一批文档交给生成链。若原文就不在候选中，优先检查检索而非生成提示。
    qa_result = answer_question(
        retrieved_docs,
        question,
        return_context = return_context,
        return_sources = return_sources,
    )

    # 两个返回开关全关时拿到字符串。此例打开 context，因此按字典读取；get 允许 sources 缺失。
    if isinstance(qa_result, str):
        answer = qa_result
        context = None
        sources = None
    else:
        answer = qa_result["answer"]
        context = qa_result.get("context")
        sources = qa_result.get("sources")

    if return_sources:
        print("\n=== 来源摘要 ===")
        for item in sources:
            print(f"\n--- 来源 {item['index']} ---")
            print("source:", item["source"])
            print("page:", item["page"])
            print("preview:", item["preview"])

    if return_context:
        print("\n=== QA 上下文 ===")
        print("context 长度:", len(context))
        print("context 预览:", context[:500])

    print("\n=== 最终回答 ===")
    print(answer)


if __name__ == "__main__":
    main()