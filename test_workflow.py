# 历史诊断脚本。观察关键字分发。先看测试字典，再跟到 classify_intent 和 route_by_intent。
from src.graph.workflow import build_workflow


# 逐个调用编译图，向终端输出识别意图和结果。最后一例 QA 依赖已有应用索引，忽略 file_path。
def main():
    # 图在循环外编译一次。复用的是节点与边的定义，多轮会话的持久化要另看 V3 的 ChatService 与 Store。
    app = build_workflow()

    # intent=None 触发关键字判断。页面通常传入明确模式，所以同样的问题可能走不同节点。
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

        # 每次 invoke 接收独立输入，返回字典形态的最终状态。这里的 app 是已编译的图。
        # 这里直接调用文档图。办事大厅的暂停和恢复属于 src/state/approval.py 的另一条执行路径。
        output = app.invoke(case)

        print("识别意图:", output["intent"])
        print("结果:\n", output["result"])


if __name__ == "__main__":
    main()