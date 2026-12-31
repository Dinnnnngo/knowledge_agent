# workspace 复用的显示层。先看页面名到请求模式的映射，再读 welcome 和 render_turn 如何展示一轮结果。
"""工作台的纯展示组件。只用静态图形和固定文案生成 HTML，用户输入交给 Streamlit。"""
from pathlib import Path
from base64 import b64encode
from time import monotonic, sleep

import streamlit as st
from src.ui.document_center import markdown_report

HERE = Path(__file__).parent
LABELS = {"local": "本地 Qwen", "qwen4": "百炼 · Qwen4-35B-A3B", "glm": "智谱 · GLM"}
PAGES = ("智能助手", "企业知识库", "业务查询", "我的文档", "办事大厅", "执行概览")
DOC_MODES = {"文档问答": "qa", "文档总结": "summary", "任务拆解": "task", "风险提取": "risk",
             "联合总结": "joint", "文档对比": "compare"}
# ** 将文档模式字典展开合并到入口映射。界面用中文标签，接口和历史记录用稳定的英文键。
MODES = {"智能助手": "agent", "智能问答": "policy", "智能查询": "business", **DOC_MODES}
MODEL_NAMES = {"qwen4-35b-a3b": "Qwen4-35B-A3B", "qwen3.5:4b": "本地 Qwen3.5", "glm-4.7-flash": "GLM-4.7-Flash"}
TOOLS = {"lookup_purchase_order": "查询采购单", "search_policy": "查找制度", "policy_lookup": "匹配企业制度",
         "knowledge_qa": "检索文档", "summarize_document": "总结文档",
         "generate_tasks": "拆解任务", "extract_risks": "提取风险", "joint": "联合总结", "compare": "文档对比"}


# 页面初始化时载入本模块旁的样式文件，路径跟随源码位置，不依赖启动目录。
def styles():
    st.html(HERE / "workspace.css")


# 在当前容器绘制固定品牌标识，HTML 中不拼接用户提供的文字。
def brand():
    st.html('<div class="ka-brand"><i></i><strong>知库</strong><span>Knowledge Agent</span></div>')


# 按当前模式绘制无历史时的引导页面。标题和说明从同一条记录解包，避免错配。
def welcome(mode):
    titles = {
        "agent": ("今天想办点什么？", "查企业制度、核对采购单、分析文档，或前往办事大厅办理审批。"),
        "policy": ("想了解哪项制度？", "只查内置企业制度，回答可展开核对原文。可以接着问「那八千呢？」或「云川呢？」"),
        "business": ("想核对哪笔采购单？", "只读查询星湾采购单，可追问金额、状态和审批依据。试算不会修改订单。"),
        "qa": ("从文档中寻找答案", "只检索你指定范围内的已索引文档，可展开引用核对原文。"),
        "summary": ("提炼文档要点", "选择一份文档，可指定需要重点核对的内容。"),
        "task": ("把文档拆成任务", "选择一份文档，查看待办事项和优先级。"),
        "risk": ("识别文档中的风险", "选择一份文档，核对潜在影响、信息缺口和建议。"),
        "joint": ("将多份材料整理成一份摘要", "按全文分批提取依据，再合并要点。长文可能遗漏细节，请核对引用。"),
        "compare": ("逐项对比文档", "按选择顺序并列对照原文，关注差异和缺失信息。长文可能遗漏细节，请核对引用。"),
    }
    title, help_text = titles[mode]
    image = b64encode((HERE / "book.svg").read_bytes()).decode("ascii")
    st.html(f'<div class="ka-welcome"><img alt="" src="data:image/svg+xml;base64,{image}">'
            f'<h1>{title}</h1><p>{help_text}</p></div>')


# 在用户气泡中按纯文本显示问题，避免把提问中的 Markdown 当成页面指令解析。
def user_message(text):
    with st.chat_message("user"):
        st.text(text)


# 输入已完成的回答，返回供 st.write_stream 迭代的生成器。视觉逐字显示与后端 SSE 进度相互独立。
def answer_chunks(text):
    """只对已校验正文做打字展示。短句逐字，长文最多更新 60 帧。"""
    frames = min(len(text), 60)
    start = monotonic()
    offset = 0
    for frame in range(1, frames + 1):
        # 渲染本身有耗时，按目标时刻等待，避免长文越播越慢。
        delay = start + (frame - 1) * 0.03 - monotonic()
        if delay > 0:
            sleep(delay)
        # 用累计比例计算切片终点，末帧一定到达全文长度。yield 暂停并保留局部变量，下次取值时续跑。
        end = len(text) * frame // frames
        yield text[offset:end]
        offset = end


# 接收后端一轮记录，直接绘制消息、来源和执行详情。* 后的 animate 必须以关键字方式传入。
def render_turn(row, *, animate=False):
    user_message(row["question"])
    with st.chat_message("assistant"):
        model = MODEL_NAMES.get(row["model"], row["model"])
        source = row.get("channel") or "知库助手"
        st.caption(f"{source}　·　{model}　·　{row['elapsed']:.2f} 秒")
        if row.get("scope") and row["mode"] not in ("joint", "compare"):
            st.caption(f"问答范围 · 指定的 {len(row['scope'])} 份文档")
        if row["document"] and row["mode"] != "qa":
            st.caption("分析文档 · " + row["document"])
        # 只有本轮正常完成且启用动画才分帧，回看历史时可直接显示全文。
        if animate and row["reason"] == "final":
            st.write_stream(answer_chunks(row["answer"]), cursor="▍")
        else:
            st.markdown(row["answer"])
        # 引用编号与传给模型的顺序一致。候选也保留原编号，便于排查检索问题。
        sources = row["sources"]
        if sources:
            count = sum(bool(p["cited"]) for p in sources)
            verb = "选取" if row["mode"] in ("joint", "compare") else "检索到"
            title = f"引用 {count} 处　·　{verb} {len(sources)} 个片段" if count else f"检索候选 {len(sources)} 条 · 未引用"
            with st.expander(title, icon=":material/library_books:"):
                # 先 enumerate 再排序。已引用项的排序键为 False，排在前面但片段号仍与回答一致。
                for i, p in sorted(enumerate(sources, 1), key=lambda pair: not pair[1]["cited"]):
                    page = f" · 第 {p['page']} 页" if p.get("page") else ""
                    st.text(f"{'引用' if p['cited'] else '候选'} [片段{i}] {p['source']}{page}")
                    st.text(p["text"])
        if row.get("evidence"):
            with st.expander("订单与制度依据", icon=":material/fact_check:"):
                for item in row["evidence"]:
                    st.json(item)
        with st.expander("执行记录", icon=":material/timeline:"):
            st.json({"ID": row["trace_id"], "状态": row["reason"], "工具": row["tools"], "用量": row["usage"]})
        # 仅成功的文档回答提供导出，trace_id 将下载按钮绑定到唯一轮次。
        if row["reason"] == "final" and source == "我的文档":
            st.download_button("导出 Markdown", data=markdown_report(row),
                               file_name=f"知库-{row['trace_id'][:8]}.md", mime="text/markdown",
                               icon=":material/download:", key="export_" + row["trace_id"], on_click="ignore")
