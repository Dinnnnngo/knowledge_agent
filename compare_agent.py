# 历史助手对照实验。先读固定题集校验，再看 ask 的逐题调用与结果落盘。运行会向获准的云端发送测试材料。
"""复用上次虚构测试集，从第一题开始串行实测。只在显式确认后发送至智谱及可选的百炼 Qwen4。"""
import argparse
import hashlib
import time
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.agent.conversation import ask, policy_index
from src.llm.credentials import configured_key
from src.llm.selection import Selection, use_model
from src.rag import library


# 解析确认和续跑选项，将逐轮结果写到 reports。缺少授权、配置或基准报告时不能完成实验。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-glm", action="store_true", help="同意发送虚构材料并接受可能的费用")
    parser.add_argument("--confirm-qwen4", action="store_true", help="另同意发送固定虚构用例至北京百炼 Qwen4，可能收费")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.confirm_glm or not configured_key("glm"):
        parser.error("需要本机智谱配置和 --confirm-glm")
    folder = Path(__file__).resolve().parent / "reports"
    providers = ["local", "glm"]
    if args.confirm_qwen4:
        if not configured_key("qwen4"):
            parser.error("请配置北京百炼 DASHSCOPE_API_KEY")
        providers.insert(0, "qwen4")
    path = folder / ("agent_trio.json" if args.confirm_qwen4 else "agent_pair_v25.json")
    if path.exists() and not args.resume:
        parser.error("请先另存已有 V2.5 结果。")
    # 这里读取既有 agent_pair.json，脚本本身不生成初始语料。下面的摘要比对防止题目或文档被意外替换。
    original = json.loads((folder / "agent_pair.json").read_text(encoding="utf8"))
    report = dict(cases=original["cases"], docs=original["docs"], results=[])
    digest = hashlib.sha256(json.dumps([report["cases"], report["docs"]], sort_keys=True).encode()).hexdigest()
    if digest != "65845f018cf9738ff3db6f71dade65f06b4bbfb271d35885efbe2dc387705ba4":
        parser.error("用例发生变化，停止外发。")
    if args.resume:
        saved = json.loads(path.read_text(encoding="utf8"))
        if any(saved[k] != report[k] for k in ("cases", "docs")):
            parser.error("用例不一致，无法续跑。")
        report = saved
    # 为每个提供方单独记住上一轮单号，避免模型甲的回答影响模型乙的追问。
    orders = dict.fromkeys(providers)
    indexes = {}
    # 临时改写 library.ROOT，文件与测试索引落在临时目录。退出 with 后恢复模块变量。
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp, patch.object(library, "ROOT", Path(tmp)):
        files = {k: library.save_upload(k + ".txt", v.encode()) for k, v in report["docs"].items()}
        for n, (_, question, doc, _, _) in enumerate(report["cases"], 1):
            if n == 13 and len(report["results"]) < len(providers) * len(report["cases"]):
                library.rebuild([files["简报"], files["长文"]])
            # 用取模和列表切片轮换每题的首答者，兼容两方和三方对照。
            offset = (n - 1) % len(providers)
            for provider in providers[offset:] + providers[:offset]:
                # next 只取第一个匹配结果。续跑跳过已完成请求前仍须恢复该轮单号，否则下一题的上下文会断开。
                old = next((r for r in report["results"] if (r["n"], r["provider"]) == (n, provider)), None)
                if old:
                    orders[provider] = old["order"]
                    continue

                # 传给 ask 的检索回调。闭包在调用时读取当前 provider，首次检索才建索引，返回最多四个候选。
                def search(query):
                    if provider not in indexes:
                        indexes[provider] = policy_index()
                    return indexes[provider].similarity_search(query, k=4)

                choice = Selection() if provider == "local" else Selection(
                    provider, configured_key(provider), True, on_retry=print if provider == "glm" else None)
                # 选择仅在当前上下文中生效。一次 ask 可能在本地被拦截，这时没有模型工具轨迹。
                with use_model(choice):
                    turn = ask(question, orders[provider], selected=files[doc], policy_search=search)
                orders[provider] = turn.order_id
                result = turn.result
                row = dict(n=n, provider=provider, model=choice.label, answer=turn.answer, order=turn.order_id,
                           reason=result.reason if result else "guard", trace=result.trace if result else [],
                           elapsed=round(choice.usage.elapsed, 3), usage=asdict(choice.usage))
                report["results"].append(row)
                # 先写临时文件再替换报告。文件被短暂占用时重试的是替换操作，不会再次请求模型。
                tmpfile = path.with_suffix(".tmp")
                tmpfile.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
                for attempt in range(6):
                    try:
                        tmpfile.replace(path)
                        break
                    except PermissionError:
                        if attempt == 5:
                            raise
                        time.sleep(0.2 * (attempt + 1))
                print(n, provider, row["elapsed"], row["reason"], choice.usage.retries, flush=True)
                if provider != "local" and any(x in turn.answer for x in ("401", "403", "余额不足")):
                    raise SystemExit("认证或余额异常，停止。")


if __name__ == "__main__":
    main()
