from langchain_ollama import OllamaEmbeddings
from src.utils.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL


def get_embeddings():
    return OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )