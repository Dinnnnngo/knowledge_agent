# knowledge_agent

一个本地知识库问答项目初版，当前基于 `LangChain`、`ChromaDB` 和 `Ollama` 搭建。

## 当前状态

这是一个早期版本，核心方向已经具备：

- 文档加载与切分
- 向量存储与检索
- 基于本地模型的问答链路
- 基础测试脚本

## 环境准备

1. 创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. 配置环境变量：

复制 `.env.example` 为 `.env`，按本机环境修改。

## 运行说明

当前项目仍在迭代中，建议先从测试脚本或 `src/` 下模块入口开始调试和验证。

## 说明

- `.env`、`.venv`、本地数据库和缓存文件已通过 `.gitignore` 排除，不会上传到 GitHub。
- 这是初版项目，后续可以继续补充 Web UI、完整启动入口、使用示例和部署说明。
