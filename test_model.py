# 历史诊断脚本。直连模型。先看 get_chat_model 的配置，再看 invoke 返回的消息对象。
from src.llm.model import get_chat_model

# 直接运行时发送固定问题。这里只打印 content，空白消息也可能正常退出。
def main():
    # 独立运行使用默认模型选择，没有经过工作台的提供方切换或云端同意流程。
    model = get_chat_model()
    # 直接 invoke 取得整条消息，本例没有调用 require_text，也没有经过生成链的质量检查。
    result = model.invoke("请用一句话介绍你自己。")
    print(result.content)

if __name__ == "__main__":
    main()