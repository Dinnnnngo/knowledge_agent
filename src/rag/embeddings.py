# 阅读顺序：vectorstore.py 的两个入口 → 此工厂 → library.search。
# 文档片段与问题需要在相同的向量空间中比较，模型名和本机地址统一来自 utils/config.py。
import httpx
from src.llm.selection import measure
from langchain_ollama import OllamaEmbeddings
from src.utils.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL


# 继承 OllamaEmbeddings，仅对问题编码增加耗时记录。创建对象时尚未传正文，Chroma 在读写阶段调用编码方法。
# 建库调用 embed_documents 处理片段，查询调用 embed_query 处理问题；自然语言答案另由聊天模型生成。
class TimedEmbeddings(OllamaEmbeddings):
    # 传入问题字符串，super() 委托父类得到向量。计时上下文在返回或异常退出时一并结束。
    def embed_query(self, text):
        with measure("查询向量化"):
            return super().embed_query(text)


# 给新建和打开索引的两条路径提供相同配置的客户端，避免切换对话模型时误换向量空间。
def get_embeddings():
    return TimedEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
        # 限制连接和相邻两次读取之间的等待，不能据此承诺整轮问答的总时间。
        # 禁用环境代理，目标服务由配置选择。Windows 原生和容器内访问宿主机的地址不同。
        client_kwargs={"timeout": httpx.Timeout(120.0, connect=5.0), "trust_env": False},
    )