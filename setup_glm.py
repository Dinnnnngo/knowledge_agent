# 保留的 V2 配置工具，独立手动运行。先看导入的 CONFIG 决定实际位置，再看 main 的输入和写入分支。
# 下方版本名沿用历史界面文案。V3 启动工作台无需先运行此脚本。
"""一次性在本机创建 V2 配置。不覆盖已有文件，也不测试网络。"""
import tkinter as tk
from tkinter import simpledialog, messagebox

from src.llm.credentials import CONFIG


# 从对话框取得输入，已有文件或取消时直接返回。成功的结果是创建配置文件，函数不返回密钥。
def main():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if CONFIG.exists():
        messagebox.showinfo("Knowledge Agent", "已有 .env，请在本机编辑 ZHIPU_API_KEY。不会覆盖。")
        return
    # show 仅遮挡屏幕上的字符，磁盘文件仍为明文。后续字符检查不能证明远端认证成功。
    key = simpledialog.askstring("Knowledge Agent V2 · 本机配置",
        f"请粘贴智谱标准 API Key，确定后明文保存到 {CONFIG}。\n仅限私人电脑，勿分享此文件。取消可稍后配置。", show="*")
    if not key:
        return
    key = key.strip()
    if not (key.isascii() and key.isprintable()) or " " in key or not key:
        messagebox.showerror("配置失败", "请检查输入，密钥不能包含空白或非 ASCII 字符。")
        return
    # x 表示独占创建。即使前面检查后另一进程创建了同名文件，这一步也会失败而不会清空原文件。
    with CONFIG.open("x", encoding="utf-8") as f:
        f.write("ZHIPU_API_KEY=" + key + "\n")
    print("配置已保存。")


if __name__ == "__main__":
    main()
