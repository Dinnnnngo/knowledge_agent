from src.llm.model import get_chat_model

def main():
    model = get_chat_model()
    result = model.invoke("请用一句话介绍你自己。")
    print(result.content)

if __name__ == "__main__":
    main()