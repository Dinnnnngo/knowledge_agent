# 先读 library.rebuild 与 library.search，再对照本文件的写入和打开路径，最后追到 embeddings.py。
# Chroma 负责保存片段、元数据及向量。library.py 在服务端选择版本目录，另行管理关键词索引和活动清单。
from pathlib import Path
from langchain_community.vectorstores import Chroma
from src.rag.embeddings import get_embeddings


# 将非空 Document 列表写入指定持久化目录并返回 Chroma 对象。默认目录供旧入口使用。
def build_vectorstore(documents, persist_directory="data/chroma_db", reset: bool = True):
    if not documents:
          raise ValueError("documents 不能为空")
    
    db_path = Path(persist_directory)
    
    # 注意 reset 的实际含义：True 遇已有路径会拒绝写入。False 允许复用路径，调用方应自行避免重复插入。
    if reset and db_path.exists():
        raise FileExistsError(f"为保护已有索引，请选择新目录：{db_path}")
    
    embeddings = get_embeddings()
    # from_documents 取正文做批量编码，并让元数据随片段落库。应用用新版本目录，成功后才更新入口文件。
    # 本函数只完成向量侧写入。即使拿到返回对象，也需要等关键词库完成并切换 active.json 才能从应用查到。
    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectordb


# 按路径返回可查询的 Chroma 对象。这里只检查路径存在，网页还会在 library.search 中检查库文件。
def load_vectorstore(persist_directory="data/chroma_db"):
    db_path = Path(persist_directory)

    if not db_path.exists():
        raise FileNotFoundError(f"向量库目录不存在: {persist_directory}")

    embeddings = get_embeddings()
    # 重新提供编码器供查询文本使用。此处没有传入文档，打开旧索引无需再次编码全部片段。
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    return vectordb