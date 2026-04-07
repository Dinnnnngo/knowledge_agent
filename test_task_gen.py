from src.ingest.loader import load_document
from src.chains.task_gen import generate_tasks


def main():
    file_path = "data/docs/test_task.txt"

    docs = load_document(file_path)
    full_text = "\n\n".join([doc.page_content for doc in docs])

    print("=== 文档信息 ===")
    print("文档数:", len(docs))
    print("全文长度:", len(full_text))
    print("内容预览:", full_text[:300])

    result = generate_tasks(full_text)

    print("\n=== 任务拆解结果 ===")
    print(result)


if __name__ == "__main__":
    main()