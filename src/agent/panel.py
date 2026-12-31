# 早期 Streamlit 入口的助手面板。按 render_assistant → conversation.ask → _render_answer 阅读。
# V3 工作台使用服务层会话存储，下面的八轮限制仅针对本面板的 session_state。
"""智能助手视图。Streamlit 重跑时只回显 Turn，提交新问题才执行工具。"""
import streamlit as st

from src.llm.fallback import local_retry
from src.llm.selection import use_model
from src.agent.conversation import Turn, ask, policy_index


# 缓存无参工厂返回的制度索引，让 Streamlit 重跑时可复用嵌入结果。
@st.cache_resource(show_spinner=False)
def _policies():
    # 进程内可共享的只有固定演示语料。不能把某个用户的问题、单号或上传文档放进这个缓存。
    return policy_index()


# 作为 policy_search 回调接收模型检索词，返回演示集合中最多四条候选。
def _search(query: str):
    return _policies().similarity_search(query, k=4)


_LABELS = {"qa": "知识问答", "summary": "文档总结", "task": "任务拆解", "risk": "风险提取"}


# 展开本轮证据列表。enumerate 先绑定编号，排序键把已引用项排在前面，只影响展示。
def _render_sources(passages):
    # 先展示已引用片段，但保留原检索编号。按排序后的位置重编号会使答案指向另一份证据。
    for index, doc in sorted(enumerate(passages, 1), key=lambda pair: not pair[1]["cited"]):
        group = "答案引用" if doc["cited"] else "其他候选"
        page = f" · 第 {doc['page']} 页" if doc.get("page") else ""
        with st.expander(f"{group} · [片段{index}] {doc['source']}{page}", expanded=doc["cited"]):
            st.text(doc["text"])


# 读取一轮 Turn，按是否有轨迹渲染本地提示或模型结果，并把实际工具调用单独展开。
def _render_answer(turn: Turn):
    result = turn.result
    if turn.model_label:
        st.caption(turn.model_label)
    if not result:
        st.info(turn.answer)
        return
    # 取提交时的文件和证据快照，用户换文档后历史记录仍指向原始来源。
    item = result.trace[-1]["result"] if result.trace else {}
    if "intent" in item:
        st.caption(f"{_LABELS[item['intent']]} · {item['source']}")
    elif turn.order_id or any(e["name"] in {"lookup_purchase_order", "search_policy"} for e in result.trace):
        st.caption("星湾采购演示 · 虚构数据")
    if result.reason != "final" or turn.answer != result.answer:
        st.warning(turn.answer)
    else:
        st.markdown(turn.answer)
    if item.get("intent") == "qa":
        _render_sources(item["passages"])
    st.caption(f"{result.steps} 步 · {len(result.trace)} 次工具请求 · 总计 {result.elapsed_s:.2f} 秒"
               f" · 调度模型 {result.model_s:.2f} 秒 · {result.reason}")
    for event in result.trace:
        data = event["result"]
        status = data.get("error", "成功")
        title = f"第 {event['step']} 步 · {event['name']} · {status} · {event['elapsed_s']:.3f} 秒"
        with st.expander(title, expanded="error" in data):
            st.caption("应用补查的参数" if event.get("origin") == "application" else "模型请求的参数")
            st.json(event["args"])
            st.caption("工具返回")
            if "intent" in data:
                st.text(f"{_LABELS[data['intent']]} · {data['source']} · 正文 {len(data['answer'])} 字符")
                st.caption("工具耗时包含工作流内部的模型推理，完整结果已在上方展示。")
            elif "passages" in data:
                for index, doc in enumerate(data["passages"], 1):
                    st.text(f"{index}. {doc['source']}\n{doc['text']}")
            else:
                st.json(data)


# 读取文件、模型选择和版本，渲染历史并处理一次提交。页面重跑后从会话恢复，函数通过 UI 更新反馈结果。
def render_assistant(selected, choice, version=None):
    history = st.session_state.setdefault("assistant_turns", [])
    left, right = st.columns([4, 1])
    if right.button("清空对话", disabled=not history):
        history.clear()
        st.session_state.pop("failed_cloud", None)
        st.rerun()
    previous = history[-1].order_id if history else None
    left.subheader("智能助手")
    subject = f"{selected.name} · {selected.parent.name[:6]}" if selected else "未选择"
    left.caption(f"分析文档 · {subject}　｜　演示单号 · {previous or '未指定'}　｜　保留最近 8 轮")
    if not history:
        st.info("试着问「知识库中的培训预算是多少？」或「总结所选文档」「列出待办事项」「有哪些风险？」")
        st.caption("也可以查 PO-1001，再追问「这笔订单谁审批？」。查询上传的采购资料时请写明“知识库”。")
    for turn in history:
        with st.chat_message("user"):
            st.text(turn.question)
        with st.chat_message("assistant"):
            _render_answer(turn)

    question = st.chat_input("输入问题或一项文档分析请求", max_chars=500, disabled=not choice.ready)
    pending = st.session_state.get("failed_cloud") or st.session_state.get("retry_once")
    # 重试时比对当时的文件和版本，防止用户换了材料却沿用上次请求。
    if pending and pending[0] == "agent" and pending[1:3] == (selected, version) and not question:
        if local_retry(pending) and choice.provider == "local":
            question, previous = pending[3:]
    else:
        st.session_state.pop("failed_cloud", None)
        st.session_state.pop("retry_once", None)
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"), st.spinner(f"{choice.label} 正在选择工具并执行…"), use_model(choice):
            # 循环每完成一个工具就传入事件字典，此回调只更新耗时与状态，不追加第二份聊天记录。
            def progress(event):
                status = event["result"].get("error", "已返回")
                st.caption(f"第 {event['step']} 步 · {event['name']} · {status} · {event['elapsed_s']:.3f} 秒")

            turn = ask(question, previous, selected=selected, policy_search=_search, on_event=progress)
        if choice.provider != "local" and turn.result and (
                turn.result.reason in {"model_error", "model_timeout"} or
                any(e["result"].get("error") == "cloud_error" for e in turn.result.trace)):
            st.session_state.failed_cloud = ("agent", selected, version, question, previous)
        turn.model_label = choice.label
        # 先保存再重跑，标题、清空按钮和历史记录便会使用同一个快照。
        st.session_state.assistant_turns = [*history[-7:], turn]
        st.rerun()
