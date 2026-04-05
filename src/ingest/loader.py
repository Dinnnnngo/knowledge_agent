from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader


def load_document(file_path: str):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if not path.is_file():
        raise ValueError(f"路径不是文件: {file_path}")

    suffix = path.suffix.lower()

    try:
        if suffix in [".txt", ".md"]:
            loader = TextLoader(str(path), encoding="utf-8")
            docs = loader.load()
        elif suffix == ".pdf":
            loader = PyPDFLoader(str(path))
            docs = loader.load()
        else:
            raise ValueError(f"暂不支持的文件类型: {suffix}")
    except Exception as e:
        raise RuntimeError(f"加载文档失败: {file_path}") from e

    if not docs:
        raise ValueError(f"文档为空或未解析出内容: {file_path}")

    return docs