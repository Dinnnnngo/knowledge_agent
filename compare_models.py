# 独立问答对照脚本。先读 main 的 show 分支了解报告字段，再沿 run → run_expanded 看实际请求。
"""同一套 30 题，每个提供方保存独立报告。仅显式选择云端并确认后才发送虚构材料。"""
import argparse
from src.llm.credentials import configured_key
import getpass
import json
import warnings
from pathlib import Path

from src.evaluation.expanded import run_expanded
from src.llm.cloud import CloudError, MODELS
from src.llm.selection import Selection, use_model

REPORTS = Path(__file__).resolve().parent / "reports"


# 按提供方选择报告，resume 决定是否接续旧结果。完成后打印汇总，存在错误题会抛异常。
def run(provider, resume=False):
    path = REPORTS / f"comparison_{provider}.json"
    if path.exists() and not resume:
        raise ValueError("已有该平台报告，请使用 --resume 或先另存旧报告。")
    if resume and not path.is_file():
        raise ValueError("没有可续跑的报告。")
    choice = Selection()
    # 本地沿用默认选择。云端要求二次确认，即使已经配置密钥也可以在此取消。
    if provider != "local":
        print(f"即将向 {MODELS[provider]} 发送固定虚构问答及证据，最多 30 题，可能收费。")
        if input("确认发送请输入 YES，其他输入取消：").strip() != "YES":
            return
        with warnings.catch_warnings():
            # 无法隐藏键盘输入时停止，避免把密钥留在命令记录里。
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = configured_key(provider) or getpass.getpass("API Key（输入隐藏）：")
        choice = Selection(provider, key, True, on_retry=print if provider == "glm" else None)
    # with 限定模型选择的生效范围，底层评测读取同一上下文；退出后恢复原选择。
    with use_model(choice):
        report = run_expanded(resume, path)
    print(path.name, report["chat"], report["counts"], report.get("usage", {}))
    if report["counts"]["errors"]:
        raise ValueError("存在失败题目，请检查报告。")


# 将命令行选项分发到只读汇总或实测。show 读取已有 JSON，未运行与报告未完成分别展示。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=["local", *MODELS, "show"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.provider == "show":
        for provider in ("local", *MODELS):
            path = REPORTS / f"comparison_{provider}.json"
            if not path.exists():
                print(provider, "未运行")
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            print(report["chat"], "完整" if report["complete"] else "未完成",
                  report["counts"], report["timings"], report.get("usage", {}))
        return
    try:
        run(args.provider, args.resume)
    except (ValueError, CloudError, getpass.GetPassWarning, EOFError) as exc:
        parser.error(str(exc) or "无法读取安全输入。")


if __name__ == "__main__":
    main()
