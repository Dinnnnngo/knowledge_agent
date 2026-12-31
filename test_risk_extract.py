# 历史单链观察脚本。直接运行会读取项目样例并调用本地模型，先看加载，再跟到风险提取链。
# 仅打印结果。若要检查四路工作流的断言，参阅 test_app_live.py。
from src.ingest.loader import load_document
from src.chains.risk_extract import extract_risks


# 读取固定样例并打印单批风险分析。V3 的 workflow.run_risk_extract 会先规划批次，多段时转入 merge_risks。
def main():
    file_path = "data/docs/test_task.txt"

    docs = load_document(file_path)
    # 列表推导式收集各 Document 的正文，join 用空行分隔；元数据不会拼进文本。
    full_text = "\n\n".join([doc.page_content for doc in docs])

    print("=== 文档信息 ===")
    print("文档数:", len(docs))
    print("全文长度:", len(full_text))
    print("内容预览:", full_text[:300])

    # 逐项对照原文依据和影响，尤其留意模型是否把推断写成了已知事实。
    # 本例将合并后的全文一次传入，因此不能验证长文档多段风险的合并效果。
    result = extract_risks(full_text)

    print("\n=== 风险提取结果 ===")
    print(result)


if __name__ == "__main__":
    main()