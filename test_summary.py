# 历史单链观察脚本。直接运行会读取项目样例并调用本地模型，先看加载，再跟到总结链。
# 仅打印结果。若要检查四路工作流的断言，参阅 test_app_live.py。
from src.ingest.loader import load_document
from src.chains.summary import summarize_document


# 直接把整篇样例交给单批总结链并打印。V3 的 workflow.run_summary 会先做预算规划，必要时分段再汇总。
def main():
    file_path = "data/docs/test.txt"

    docs = load_document(file_path)
    # 列表推导式收集各 Document 的正文，join 用空行分隔；元数据不会拼进文本。
    full_text = "\n\n".join([doc.page_content for doc in docs])

    print("=== 文档信息 ===")
    print("文档数:", len(docs))
    print("全文长度:", len(full_text))
    print("内容预览:", full_text[:300])

    # 核对时间、责任主体和概述。星期检查在 invoke_document_chain 中执行。
    # 此调用省略用户的总结侧重点。正文校验和一次纠正的路径可从 summarize_document 继续跟入。
    summary = summarize_document(full_text)

    print("\n=== 总结结果 ===")
    print(summary)


if __name__ == "__main__":
    main()