# 应用、聊天客户端和向量客户端共享这些模块常量。先看两个模型名的来源，再到 llm/model.py 和 rag/embeddings.py。
"""Select installed local models using process variables only."""
import os

# 容器内的回环地址指向容器自身。标志为 1 时使用宿主机地址，让容器访问部署在宿主机的 Ollama。
OLLAMA_BASE_URL = ("http://host.docker.internal:11434" if os.getenv("KA_CONTAINER") == "1"
                   else "http://127.0.0.1:11434")
# 模块导入时从进程环境取值。未设置才使用第二个参数；运行中改变环境通常要重启进程才能重新初始化。
OLLAMA_MODEL = os.getenv("KNOWLEDGE_CHAT_MODEL", "qwen3.5:4b")
# 建库和检索须使用兼容的向量空间。library.search 对照活动清单中的模型名称，名称变更时提示重建。
OLLAMA_EMBED_MODEL = os.getenv("KNOWLEDGE_EMBED_MODEL", "nomic-embed-text-v2-moe:latest")
# 这个固定标记不决定某次聊天走哪个平台。V3 的云端选择通过 llm.selection 单独传递。
APP_ENV = "local"

# 对两个名称做大小写无关的子串检查，命中时导入直接失败。这只是一道命名检查，不能验证模型的真实部署方式。
# 下方限制只检查两个 Ollama 配置项。即使云端聊天可用，模块导入时仍要先通过这项本地模型名称检查。
if any("cloud" in model.lower() for model in (OLLAMA_MODEL, OLLAMA_EMBED_MODEL)):
    raise ValueError("此应用只支持本地模型。")
