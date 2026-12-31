# 直接运行的本地模型验收。先对照 CASES 里的预期，再沿 graph.invoke 读到任务链和 Markdown 渲染。
# 每组元组依次存文件名主体、原文、当前待办原句和条件任务原句。
"""Run the four task-admission regression cases against the installed Ollama model."""
from pathlib import Path
from tempfile import TemporaryDirectory

from src.graph.workflow import build_workflow


CASES = [
    ("青禾采购", "青禾项目采购纪要。档案复印预算为六千元。行政组须在周四提交询价记录。签批人尚未指定。",
     ["行政组须在周四提交询价记录。"], []),
    ("青禾归档", "青禾项目归档快照。上期档案复印实际支出为四千元。合同已归档，收据已核对。本期没有待办事项。", [], []),
    ("白鹭配送", "白鹭配送通知。只有在承运商书面确认延误后，调度组才向门店发送延期通知。目前尚未收到书面确认。客服组须登记今日来电。",
     ["客服组须登记今日来电。"], ["只有在承运商书面确认延误后，调度组才向门店发送延期通知。"]),
    ("松林交接", "松林交接纪要。原计划由仓储组整理设备清单，该计划已取消。请运维组复核机柜编号。差旅补助标准为每人二百元。",
     ["请运维组复核机柜编号。"], []),
]


# 逐个写入临时文档并显式指定 task。此分支直接加载文件，无需先构建向量库。
def main():
    # 编译一次文档图，每次 invoke 都显式传入新文件和任务意图，不依赖上轮对话或模型选工具。
    graph = build_workflow()
    with TemporaryDirectory() as temp:
        for name, text, current, conditional in CASES:
            path = Path(temp) / (name + ".txt")
            path.write_text(text, encoding="utf8")
            # 取最终状态的 result 字段。下方分别约束待办与条件任务，避免只看输出非空就判定通过。
            output = graph.invoke(dict(intent="task", file_path=str(path), user_query="任务拆解"))["result"]
            print(name, output, flush=True)
            # 按约定标题拆分结果。若调整展示格式，先检查这里对标题及标点的依赖。
            first, second = output.split("### 条件任务")
            # all 对空列表返回真，因此还要用计数排除意外多出的任务。
            assert first.count("建议优先级") == len(current) and all(q in first for q in current)
            assert second.count("触发条件：") == len(conditional) and all(q in second for q in conditional)
            # 配送样例同时验证未触发状态与支持它的原文，避免只看到通知动作就判为成功。
            if conditional:
                assert "当前状态：未触发" in second and "目前尚未收到书面确认" in second
            else:
                assert second.strip() == "无。"
            if not current:
                assert "无明确的当前待办。" in first


if __name__ == "__main__":
    main()
