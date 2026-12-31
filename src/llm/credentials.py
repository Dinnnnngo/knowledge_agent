# 供 API 查询可选模型、ChatService 和早期设置面板取凭证。先看字段白名单，再看环境变量与文件的优先级。
# 默认文件在项目根目录，千问 4 可由 KA_QWEN_CONFIG 显式指定其他配置路径。本模块不负责发送授权。
"""只读取 本项目的模型配置。不要将整份 .env 注入进程或缓存密钥。"""
import os
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / ".env"


# 按提供方取一个字段，优先使用非空环境变量。未知提供方、文件不可读或值不符合字符要求时返回空串，调用方据此检查就绪状态。
def configured_key(provider):
    field = {"glm": "ZHIPU_API_KEY", "qwen4": "DASHSCOPE_API_KEY"}.get(provider)
    if not field:
        return ""
    key = os.getenv(field, "").strip()
    if not key:
        # 仅显式指定时借用百炼字段，不读取其他提供商的值，不将密钥写入 V3。
        config = Path(os.getenv("KA_QWEN_CONFIG") or CONFIG) if provider == "qwen4" else CONFIG
        try:
            for line in config.read_text(encoding="utf-8-sig").splitlines():
                # partition 只在首个等号处分割，保留值中的后续等号。下划线接收不再使用的分隔符。
                name, _, value = line.partition("=")
                if name.strip() == field:
                    key = value.strip().strip("\"'").strip()
                    break
        except (OSError, UnicodeError):
            return ""
    return key if key.isascii() and key.isprintable() and " " not in key else ""
