# 历史单链观察脚本。直接运行会读取项目样例并调用本地模型，先看加载，再跟到任务拆解链。
# 仅打印结果。若要检查四路工作流的断言，参阅 test_app_live.py。
from src.ingest.loader import load_document
from src.chains.task_gen import generate_tasks


# 读取样例并输出单批任务。V3 的 workflow.run_task_gen 先按原句规划批次，多批结果由 merge_tasks 合并。
def main():
    file_path = "data/docs/test_task.txt"

    docs = load_document(file_path)
    # 列表推导式收集各 Document 的正文，join 用空行分隔；元数据不会拼进文本。
    full_text = "\n\n".join([doc.page_content for doc in docs])

    print("=== 文档信息 ===")
    print("文档数:", len(docs))
    print("全文长度:", len(full_text))
    print("内容预览:", full_text[:300])

    # 检查建议优先级只出现在当前待办，条件任务应保留触发条件和状态。
    # 追踪原句编号从分类到渲染的对应关系。这个入口不覆盖跨批编号调整。
    result = generate_tasks(full_text)

    print("\n=== 任务拆解结果 ===")
    print(result)


if __name__ == "__main__":
    main()