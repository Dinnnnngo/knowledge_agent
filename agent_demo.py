# 保留的 V2 命令行演示，在本副本从 V3 根目录运行。先看直接调用工具，再对照 run_agent 的模型选工具过程。
# 这里绕过网页和 API，不能据此推断 V3 的 MCP 传输或会话持久化已经验证。
"""从 V2 根目录启动。省略问题执行联合演示，--order 可单独验证只读工具。"""
import argparse
import json
import sys

from src.agent.loop import TOOLS, run_agent
from src.agent.tools import lookup_purchase_order

DEFAULT_QUESTION = "请查询星湾采购单 PO-1001 的金额和状态，并按星湾采购制度判断应由谁审批，注明制度来源。"


# 从命令行读取问题或采购单号，打印结果与执行轨迹，返回 0 或 1 供外层脚本判断。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 互斥组选一种输入。省略 --order 得到 None，写了选项却没带值则得到空串，专门覆盖缺参路径。
    group = parser.add_mutually_exclusive_group()
    group.add_argument("question", nargs="?")
    group.add_argument("--order", nargs="?", const="", help="直接查单，省略单号测试缺失参数")
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()
    # 直接传字典给工具的 invoke，不需要模型生成参数。布尔值转 int 将错误字段映射成退出码。
    if args.order is not None:
        order = lookup_purchase_order.invoke({"order_id": args.order})
        print(json.dumps(order, ensure_ascii=False))
        return int("error" in order)

    try:
        result = run_agent(args.question if args.question is not None else DEFAULT_QUESTION,
                           max_steps=args.max_steps)
    except Exception as exc:
        print(f"演示受阻，请检查本机 Ollama 服务、模型工具调用能力和临时库。{type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    for event in result.trace:
        print(json.dumps(event, ensure_ascii=False))
    print(f"steps={result.steps} reason={result.reason}")
    print(result.answer)
    # 集合推导按名称去重。默认联合题要求两个工具都成功过，实际金额和制度依据仍要从正文核对。
    successful = {event["name"] for event in result.trace if "error" not in event["result"]}
    if args.question is None and successful != set(TOOLS):
        print("联合演示受阻：缺少成功的查单或检索记录，请核实模型的工具调用能力。", file=sys.stderr)
        return 1
    return int(result.reason != "final")


if __name__ == "__main__":
    raise SystemExit(main())
