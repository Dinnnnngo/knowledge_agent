from langchain_ollama import ChatOllama
from src.utils.config import OLLAMA_BASE_URL, OLLAMA_MODEL

def get_chat_model(temperature: float = 0.2):
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        # reasoning=False,
    )