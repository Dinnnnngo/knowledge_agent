from pathlib import Path
import shutil
from langchain_community.vectorstores import Chroma
from src.rag.embeddings import get_embeddings


def build_vectorstore(documents, persist_directory="data/chroma_db", reset: bool = True):
    if not documents:
          raise ValueError("documents 不能为空")
    
    db_path = Path(persist_directory)
    
    if reset and db_path.exists():
        shutil.rmtree(db_path)
    
    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectordb


def load_vectorstore(persist_directory="data/chroma_db"):
    db_path = Path(persist_directory)

    if not db_path.exists():
        raise FileNotFoundError(f"向量库目录不存在: {persist_directory}")

    embeddings = get_embeddings()
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    return vectordb