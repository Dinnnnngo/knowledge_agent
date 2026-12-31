# 从 loader.py 得到 Document 后，先看这里如何划分检索单元，再读 vectorstore.py。
# library.rebuild 调用此处生成两路索引共享的片段。单篇分析另由 analysis_plan 按模型预算切分全文。
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 输入文档列表，输出带原始元数据的片段列表。默认按字符计长，不能据此精确推算模型 token 数。
# list[str] | None 表示可传字符串列表或 None。标注给读者和工具使用，运行时检查要另写。
def split_documents(
    documents,
    chunk_size: int = 500,
    chunk_overlap: int = 70,
    separators: list[str] | None = None,
):
    # 重叠用来保留跨边界的语境。本项目要求重叠小于块长，避免相邻块只重复旧内容。
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    if separators is None:
        # 从段落到标点逐级细分过长文本，末尾空串允许退到字符级。实际相邻块不保证正好重叠 70 字。
        separators = ["\n\n", "\n", "。", "！", "？", "；", " ", ""]

    # 调整这些参数只影响以后构建的索引，已经持久化的片段边界不会随源码自动变化。
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    # 按输入文档各自切分，PDF 片段继承所在页。只切裸字符串会让来源追踪变得困难。
    return splitter.split_documents(documents)