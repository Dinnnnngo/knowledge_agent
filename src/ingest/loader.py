# 沿 library.save_upload 看上传时的解析校验，再看 library.rebuild 如何重新加载并交给 rag/splitter.py。
# 上传、建库、单篇与跨文档分析共用这层适配器，后续统一处理 LangChain Document。
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader


# 接收一个磁盘路径，返回有正文的 Document 列表。即便只有一页也保留列表，调用方可统一迭代。
def load_document(file_path: str):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if not path.is_file():
        raise ValueError(f"路径不是文件: {file_path}")

    suffix = path.suffix.lower()

    try:
        if suffix in [".txt", ".md"]:
            # TXT 与 Markdown 都按 UTF-8 纯文本读取，Markdown 标记会进入正文。
            loader = TextLoader(str(path), encoding="utf-8")
            docs = loader.load()
        elif suffix == ".pdf":
            # 默认逐页提取文字，metadata 中的 page 从 0 开始。扫描图片缺少文字层时需要另做 OCR。
            loader = PyPDFLoader(str(path))
            docs = loader.load()
        else:
            raise ValueError(f"暂不支持的文件类型: {suffix}")
    except Exception as e:
        # from e 将底层异常保存在异常链中；调试编码错误时看原始原因，而非只看外层路径。
        raise RuntimeError(f"加载文档失败: {file_path}") from e

    # 列表推导式用 strip() 的结果筛除空白页，但返回的是原对象，页码和原文都保留。
    # V3 建库和跨文档分析分别在各自的展示路径把零基页码加一；加载器若先换算，引用页码就会重复偏移。
    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise ValueError(f"文档为空或未解析出内容: {file_path}")

    return docs