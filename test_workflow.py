from src.graph.workflow import build_workflow


def main():
    app = build_workflow()

    test_cases = [
        {
            "user_query": "请总结这份文档",
            "file_path": "data/docs/test.txt",
            "intent": None,
            "document_content": "",
            "retrieved_docs": None,
            "result": None,
        },
        {
            "user_query": "请列出这份文档的风险点",
            "file_path": "data/docs/test_task.txt",
            "intent": None,
            "document_content": "",
            "retrieved_docs": None,
            "result": None,
        },
        {
            "user_query": "请把这份文档拆成开发任务",
            "file_path": "data/docs/test_task.txt",
            "intent": None,
            "document_content": "",
            "retrieved_docs": None,
            "result": None,
        },
        {
            "user_query": "系统支持哪些主要功能？",
            "file_path": "data/docs/test_task.txt",
            "intent": None,
            "document_content": "",
            "retrieved_docs": None,
            "result": None,
        },
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n================ 用例 {i} ================")
        print("问题:", case["user_query"])

        output = app.invoke(case)

        print("识别意图:", output["intent"])
        print("结果:\n", output["result"])


if __name__ == "__main__":
    main()