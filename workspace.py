# Streamlit 工作台入口。启动器拉起页面，本文件负责导航、会话选择与请求编排，业务由 FastAPI 服务执行。
# 建议先读文件末尾导航分支，再逆向找 sidebar、document_options 和 talk，最后跟 stream 看事件回传。
# 与常驻 C++ 窗口的事件循环不同，控件动作通常会触发脚本从头执行。跨轮状态需明确存放。
"""V3 只通过本机 HTTP API 读写数据，刷新页面时从服务恢复会话。"""
import base64
import json
import os
from uuid import uuid4

import httpx
import streamlit as st

from src.ui.sections import approvals, business, knowledge, navigate
from src.ui.document_center import manage, multi_form
from src.ui.presentation import PAGES, LABELS, DOC_MODES, MODES, TOOLS, brand, render_turn, styles, user_message, welcome

BASE = "http://127.0.0.1:" + str(int(os.getenv("KA_PORT", "8765"))) + "/api"
HEADERS = {"X-KA-Client": "workspace"}
st.set_page_config(page_title="知库 · Knowledge Agent", page_icon=":material/auto_stories:", layout="wide")
styles()


# 装饰器按 base 复用客户端实例，多个会话可能共享同一资源，不能把用户选择或对话缓存到客户端上。
@st.cache_resource
def backend_client(base):
    # Streamlit 每次交互都会重跑页面。只复用到本机 API 的连接池，文档、会话和审批仍实时读取。
    return httpx.Client(base_url=base, timeout=600, trust_env=False, headers=HEADERS)


# 普通接口的统一入口。传路由和可选请求体，成功返回解码后的数据，失败转成页面可处理的异常。
def api(route, body=None):
    # 只有 None 触发 GET。即使空字典也表示一次 POST，例如用户主动要求构建索引。
    res = backend_client(BASE).request("GET" if body is None else "POST", route, json=body)
    if not res.is_success:
        raise ValueError(res.json().get("detail", "请求失败，请检查服务状态。"))
    return res.json()


# 把一轮请求体发给聊天接口，同步读取服务端事件并更新界面，直到收到完整 result 才返回字典。
def stream(body):
    # SSE 一条事件以空行结束。只展示真实后台进度，正文通过引用与结构检查后再展示。
    # 两层 with 管理客户端与流式响应，函数中途 return 或抛错也会退出上下文并释放连接。
    with httpx.Client(timeout=90, trust_env=False, headers=HEADERS) as client:
        with client.stream("POST", BASE + "/chat/stream", json=body) as res:
            res.raise_for_status()
            event = ""
            # 多批分析只更新两行，避免把前几批的等待消息堆在屏幕上。
            progress, waiting = st.empty(), st.empty()
            # 这里与后端约定每个事件先发名称，再发单行 JSON 数据。空行或心跳不会被当成答案。
            for line in res.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    # HTTP 连接已成功也可能收到业务错误事件，需要独立处理，不能只看状态码。
                    if event == "error":
                        raise ValueError(data["detail"])
                    # 这里拿到完整答复。下方的 stage 和 tool 是执行进度，界面的逐字播放另见 presentation.answer_chunks。
                    if event == "result":
                        return data
                    if event == "start":
                        st.caption(f"{data['model']} · {data['trace_id'][:10]}")
                    elif event == "stage":
                        message = data["message"]
                        if message.startswith("模型请求"):
                            waiting.caption(message)
                        else:
                            progress.write(message)
                            waiting.empty()
                    elif event == "tool":
                        tool = TOOLS.get(data["name"], data["name"])
                        state = "完成" if data["status"] == "ok" else data["status"]
                        st.write(f"{tool} · {state} · {data['elapsed']:.2f} 秒")
                    else:
                        st.write(data["message"])
    # 断流不代表服务端没有写入。提示先恢复历史，避免直接重试导致重复生成。
    raise ValueError("连接中断，请刷新查看本轮是否已保存。")


# 新建按钮的回调只给当前模式分配新会话号，不清空已有历史。无对话模式时默认进入智能助手。
def new_session(mode):
    mode = mode or "agent"
    st.session_state.threads[mode] = uuid4().hex
    if mode == "agent":
        st.session_state.view = "智能助手"
    elif mode == "business":
        st.session_state.business_mode = "智能查询"
        st.session_state.pop("selected_order", None)
    elif mode == "policy":
        st.session_state.policy_mode = "智能问答"


# 在侧栏绘制历史选择器，返回本次操作的会话号 sid。标题可以相同，接口始终按完整 ID 定位。
def sidebar(mode):
    brand()
    # 聊天区各自保留最近选中的会话。办事大厅仍能找到旧的独立审批记录。
    # setdefault 首次创建字典，之后返回同一个对象。通过 threads 修改条目也会更新会话状态。
    threads = st.session_state.setdefault("threads", {})
    rows = api("/sessions/list", {"mode": mode}) if mode else api("/sessions")
    sessions = {s["thread_id"]: s["title"] for s in rows}
    sid = threads.get(mode) if mode else st.session_state.get("current")
    # 有历史时优先取第一项，否则生成新号。新号尚未出现在后端列表，需补一个临时选项。
    sid = sid or next(iter(sessions), uuid4().hex)
    st.button("＋ 新建会话", width="stretch", type="primary", on_click=new_session, args=(mode,))
    sessions.setdefault(sid, "新会话")
    selected = st.selectbox("历史会话", list(sessions), index=list(sessions).index(sid),
                            key=f"history_{mode}_{sid}",
                            format_func=lambda s: sessions[s] + (" · " + s[:5] if sessions[s] != "新会话" else ""))
    if mode:
        # 业务对话换会话时去掉从快查带来的单号，避免无意中让新话题引用旧订单。
        if selected != sid and mode == "business":
            st.session_state.pop("selected_order", None)
        threads[mode] = selected
    st.session_state.current = selected
    return selected


# 从健康接口获取可选模型，返回提供方与云端许可二元组。不同提供方使用独立复选框键。
def model_options():
    models = api("/health")["models"]
    provider = st.selectbox("推理模型", models, format_func=LABELS.get, key="provider")
    consent = False
    if provider != "local":
        consent = st.checkbox("同意将问题、相关追问上下文、原文和工具结果发送至所选云端，可能计费",
                              key="allow_" + provider)
    else:
        st.caption("本机推理 · 使用 Ollama")
    st.divider()
    return provider, consent


# 设置新回答是否逐步显示。只改变浏览器会话里的展示偏好，不改变模型生成和校验流程。
def typing_option():
    st.session_state.setdefault("typewriter", True)
    st.toggle("逐字显示新回答", key="typewriter",
              help="校验完成后逐步显示，长回答自动加快。关闭后立即展示完整正文。")


# 绘制上传和建库区域，返回可用文件映射与当前索引摘要。保存原件和写入索引由两个操作触发。
def file_options():
    docs = api("/documents")
    files = {x["id"]: x["name"] for x in docs["files"]}
    idx = docs["index"]
    st.subheader("我的文档")
    st.caption(f"{len(files)} 份可用文档　·　索引快照 {idx.get('chunks', 0)} 个片段")
    if idx.get("invalid"):
        st.warning("活动索引清单损坏，请重建。")
    # 比较 ID 集合以忽略排列顺序。上传目录与活动快照可以不同，问答不会因此自动重建。
    elif set(files) != set(idx.get("files", [])):
        st.caption("有文档尚未入库。文档问答需建索引，全文分析和对比可直接使用。")
    upload_files(files)
    if st.button("重建索引" if idx.get("version") else "构建索引", disabled=not files,
                 icon=":material/database:", width="stretch"):
        with st.spinner("正在构建向量与关键词索引…"):
            info = api("/knowledge/build", {})
        st.session_state.notice = f"索引已更新，共 {info['chunks']} 个片段"
        st.rerun()
    # := 让条件判断同时取得上次重跑前设置的提示，pop 避免下次交互重复展示。
    if notice := st.session_state.pop("notice", None):
        st.toast(notice)
    return files, idx


# 按任务和会话准备侧栏参数。返回顺序与 talk 从 provider 开始的位置参数对应，调整时要一并核对。
def document_options(mode, sid):
    provider, consent = model_options()
    files, idx = file_options()
    # doc 保存单文件 ID，scope 保存多个 ID，preview 是后端的处理计划。三者决定不同入口的可用性。
    doc = None
    scope = []
    preview = None
    if mode == "qa":
        # 文档问答只可选择同时存在于当前可用文件与索引中的 ID，切换会话时从最后一轮恢复范围。
        available = [i for i in files if i in idx.get("files", [])]
        if st.session_state.get("scope_thread") != sid:
            history = api("/history", {"thread_id": sid, "mode": mode})
            st.session_state.doc_scope = history[-1].get("scope", []) if history else []
            st.session_state.scope_thread = sid
        # 集合差检测已失效的历史范围。空列表代表全库，自动丢弃失效项可能无意扩大检索范围。
        if set(st.session_state.doc_scope) - set(available):
            st.warning("历史问答范围中有文件已不在索引中，请重新选择文档。")
            if st.button("重新选择问答范围"):
                st.session_state.doc_scope = []
                st.rerun()
            # st.stop 结束本次页面执行，防止下方仍然绘制能提交请求的对话框。
            st.stop()
        if available:
            scope = st.multiselect("文档问答范围", available, format_func=lambda i: files[i] + " · " + i[:5],
                                   placeholder="全部已索引文档", key="doc_scope")
            st.caption(f"已指定 {len(scope)} 份文档" if scope else f"默认检索全部 {len(available)} 份已索引文档")
    elif mode in ("joint", "compare"):
        # 按任务和会话分别保存草稿。控件切走后状态可能被清理，独立字典便于恢复选中的文件。
        key = f"multi_{mode}_{sid}"
        drafts = st.session_state.setdefault("analysis_choices", {})
        if key not in drafts:
            history = api("/history", {"thread_id": sid, "mode": mode})
            drafts[key] = history[-1].get("scope", []) if history else []
        if set(drafts[key]) - set(files):
            st.warning("之前选择的材料已不可用，请重新选择完整范围。")
            drafts[key] = []
            st.session_state[key] = []
        if key not in st.session_state:
            st.session_state[key] = drafts[key]
        scope = st.multiselect("选择分析文档", list(files), format_func=lambda i: files[i] + " · " + i[:6],
                               max_selections=4, placeholder="选择 2 至 4 份文档", key=key)
        # list 复制当前顺序。集合只适合检测缺失，跨文档比较时不能丢失用户指定的排列。
        drafts[key] = list(scope)
        st.caption("按选择顺序分析，合计最多 16 批。")
        if len(scope) >= 2:
            try:
                # 先预估处理规模，提交时服务端还会重新校验文件，预估成功并不代表已经生成报告。
                preview = api("/documents/multi-plan", dict(document_ids=scope, provider=provider))
            except ValueError as exc:
                st.warning(str(exc))
    elif files:
        doc = st.selectbox("分析文档", list(files), format_func=lambda i: files[i] + " · " + i[:5],
                           index=0 if len(files) == 1 else None, placeholder="选择已上传的文件")
        if mode == "agent":
            st.caption("所选文件用于全文分析。文档问答默认查全部已索引材料，限定范围请进入「我的文档」。")
    if doc:
        try:
            preview = api("/documents/plan", {"document_id": doc, "provider": provider})
            st.caption(f"所选文档 · {preview['chars']:,} 字符")
        except ValueError as exc:
            st.warning(str(exc))
    typing_option()
    return provider, consent, doc, bool(idx.get("version") and idx.get("files")), bool(files), preview, scope


# 以已有 ID 为基准逐份上传，成功后重跑页面刷新目录。中途失败不撤回此前成功的文件。
def upload_files(files):
    # 更换控件键只清空已成功提交的队列，不会删除已保存的文件。
    revision = st.session_state.setdefault("upload_revision", 0)
    uploads = st.file_uploader("上传文档", type=["pdf", "txt", "md"], accept_multiple_files=True,
                               max_upload_size=10, key=f"uploads_{revision}")
    if uploads and st.button(f"保存 {len(uploads)} 份文件", width="stretch", type="primary"):
        seen = set(files)
        skipped = 0
        for file in uploads:
            try:
                # PDF 等原始字节需先编码为 Base64 字符串才能放入 JSON。这个转换不提供加密。
                result = api("/documents", {"name": file.name, "content": base64.b64encode(file.getvalue()).decode()})
            except ValueError as exc:
                st.error(f"{file.name} 上传失败。{exc}")
                return
            # 成员判断结果 True 按 1 计数，随后更新集合，因而同一批里的重复文件也会被统计。
            skipped += result["id"] in seen
            seen.add(result["id"])
        st.session_state.upload_revision += 1
        st.session_state.notice = f"已新增 {len(seen) - len(files)} 份文档，跳过 {skipped} 份重复文件"
        st.rerun()


# 按模式、计划和是否使用云端显示预估说明。单任务展示批次，助手并列展示可选任务。
def analysis_hint(mode, preview, cloud):
    """只显示预估，最终方案由后端重新计算。智能助手还需要一次工具选择。"""
    if mode in ("qa", "joint", "compare") or not preview:
        return
    if mode == "agent":
        estimates = []
        for label, intent in MODES.items():
            if intent in preview:
                item = preview[intent]
                estimates.append(f"{label} {item['calls']} 次" if "calls" in item else f"{label}超限")
        st.caption("所选文档预计请求 · " + "，".join(estimates) + "。另需选工具，未含纠错和重试。")
    else:
        item = preview[mode]
        if "error" in item:
            st.warning(item["error"])
            return
        strategy = "全文分析" if item["parts"] == 1 else f"分 {item['parts']} 批分析并合并"
        cost = "云端可能计费。" if cloud else ""
        st.caption(f"{preview['chars']:,} 字符 · {strategy} · 预计 {item['calls']} 次模型请求，不含纠错和重试。{cost}")


# 对话页的一轮渲染入口。名称决定后端模式，sid 定位会话，其他参数来自侧栏，提交后重读历史。
def talk(name, sid, provider, consent, doc=None, indexed=False, has_files=False, preview=None, scope=None):
    mode = MODES[name]
    # 恢复记录同时传 thread_id 与 mode，切换功能时不会把其他模块的消息直接渲染到这里。
    history = api("/history", {"thread_id": sid, "mode": mode})
    company = ""
    order = None
    if mode == "policy":
        companies = list(dict.fromkeys(r["company"] for r in api("/policies")))
        # 从上轮结构化记忆恢复页面限定的企业。用户只在问题中提到某企业，不等于设置了页面筛选。
        saved = history[-1].get("memory", {}).get("state", {}).get("scope") if history else ""
        options = ["全部企业", *companies]
        current = st.selectbox("问答范围", options, index=options.index(saved or "全部企业"),
                               key="policy_company_" + sid)
        company = "" if current == "全部企业" else current
    elif mode == "business":
        order = st.session_state.get("selected_order")
        previous = history[-1].get("memory", {}).get("state", {}) if history else {}
        target = order or previous.get("order_id")
        if target:
            st.info(f"当前采购单　{target}　·　输入其他完整单号可切换订单")
    # 只消费一次本次请求的 ID。刷新、切换会话或中途打断时直接恢复完整历史。
    fresh = st.session_state.pop("reveal_trace", None)
    for turn in history:
        render_turn(turn, animate=turn["trace_id"] == fresh)
    if history and not order:
        last = history[-1]
        action = last.get("action") or {}
        # 回答可以提供后续操作入口，跳转只传必要的目标信息，不能代表用户同意发起申请。
        if action.get("page") == "办事大厅" or last.get("order_id"):
            st.button("前往办事大厅", icon=":material/arrow_forward:", on_click=navigate,
                      args=("办事大厅", action.get("order") or last.get("order_id")))
        elif action.get("page") == "企业知识库":
            st.button("浏览企业制度", icon=":material/library_books:", on_click=navigate, args=("企业知识库",))
    intro = st.empty()
    if not history:
        with intro.container():
            welcome(mode)
            if mode in ("agent", "business", "policy"):
                # 示例只填写草稿，发送依然需要用户明确操作。
                with st.container(key="examples"):
                    prompts = [
                        ("采购金额满一万元，谁来审批？", "policy"),
                        ("查询 PO-1001 的金额和状态", "receipt_long"),
                        ("请总结我选中的文档", "description"),
                        ("帮我发起 PO-1003 的审批申请", "fact_check"),
                    ]
                    if mode == "policy":
                        prompts = [("采购满一万元谁来审批？", "policy"), ("退货单由谁复核？", "assignment")]
                    elif mode == "business":
                        prompts = ([("这笔订单谁审批？", "policy"), ("如果降到9000元呢？", "calculate")]
                                   if order else [("查询 PO-1001 的金额和状态", "receipt_long"),
                                                  ("PO-1003 由谁审批？", "policy")])
                    for i in range(0, len(prompts), 2):
                        # zip 逐对取出列和示例，嵌套解包得到文案与图标。点击只写入下方同键的输入框。
                        for col, (prompt, icon) in zip(st.columns(2), prompts[i:i+2]):
                            if col.button(prompt, width="stretch", icon=f":material/{icon}:"):
                                st.session_state[f"prompt_{sid}_{mode}"] = prompt
    locked = provider != "local" and not consent
    if mode == "qa" and indexed:
        st.caption(f"仅检索指定的 {len(scope)} 份文档" if scope else "检索全部已索引的个人文档")
    if mode == "agent":
        with st.sidebar:
            analysis_hint(mode, preview, provider != "local")
    else:
        analysis_hint(mode, preview, provider != "local")
    # 对话框、多文档表单和单文件按钮三条路径统一形成 question，未提交时跳过后续网络调用。
    if mode in ("agent", "qa", "business", "policy"):
        key = f"prompt_{sid}_{mode}"
        needs_index = mode == "qa" and not indexed
        if needs_index:
            st.info("请先在侧栏上传并保存文档，再构建索引。" if not has_files else "请先在侧栏构建索引，再提问。")
        hint = {"agent": "向知库提问…", "qa": "根据已建库的文档提问…",
                "policy": "询问制度，或继续追问企业、金额和条款…",
                "business": "查采购单，或追问金额、状态、审批依据…"}[mode]
        if locked:
            hint = "请在侧栏勾选云端许可，或切换到本地 Qwen"
        question = st.chat_input(hint, max_chars=500, disabled=locked or needs_index, key=key)
    elif mode in ("joint", "compare"):
        question = multi_form(mode, preview, scope, locked, sid)
    else:
        if not doc:
            st.info("请在侧栏选择分析文档。" if has_files else "请先在侧栏上传并保存文档。")
        if locked:
            st.caption("请在侧栏勾选云端许可，或切换到本地 Qwen。")
        focus = st.text_input("重点关注（可选）", placeholder="例如负责人、日期、金额或验收条件",
                              max_chars=450, key=f"focus_{sid}_{doc}") if mode == "summary" else ""
        # or 从左到右短路求值，计划缺失时不会再访问 preview[mode]。
        blocked = not doc or locked or not preview or "error" in preview[mode]
        question = name + " " + focus if st.button("生成" + name, disabled=blocked, type="primary") else ""
    if question and question.strip():
        intro.empty()
        pending = st.empty()
        with pending.container():
            user_message(question.strip())
            with st.status("正在处理…", expanded=True):
                # 单文件与多文件字段分别发送。即使前端禁用了部分操作，服务端仍需独立验证请求范围。
                result = stream(dict(thread_id=sid, document_id=doc, document_ids=scope or [], provider=provider, consent=consent,
                                     company=company, order_id=order,
                                     question=question.strip(), mode=mode))
        # 快查带入的单号只用于衔接。已有有效订单或本轮被拦截时清除它，让后端记忆接管后续追问。
        if mode == "business" and (result.get("order_id") or result["reason"] != "final"):
            st.session_state.pop("selected_order", None)
        if st.session_state.typewriter:
            st.session_state.reveal_trace = result["trace_id"]
        pending.empty()
        # 本轮已由后端保存。重跑后依据 trace_id 选择需要动画展示的消息，避免再追加一条本地副本。
        st.rerun()


# 从统计接口读取有限窗口的汇总与明细，直接渲染指标卡和表格。此处不重新计算分位数。
def metrics():
    data = api("/metrics")
    stats = data["stats"]
    st.subheader("执行概览")
    st.caption("最近 100 次对话与文档请求 · 不含手动查询和审批操作，执行完成不代表答案正确。")
    if not stats:
        st.info("尚无请求记录。")
        return
    # zip 并行遍历列、标题和值，三组顺序需要一致。长度不同会在最短序列耗尽时停止。
    for col, title, val in zip(st.columns(4), ["正常结束 / 请求", "P50 秒", "P95 秒", "已报告 Token"],
                               [f"{stats['final']} / {stats['count']}", stats["p50"], stats["p95"], stats["tokens"]]):
        col.metric(title, val, border=True)
    rows = [dict(时间UTC=r["created_at"], 模型=r["model"], 状态=r["reason"], 秒=r["elapsed"],
                 请求=r["calls"], 重试=r["retries"], Token=r["tokens"],
                 工具=" → ".join(t["name"] for t in r["tools"]), ID=r["trace_id"]) for r in data["runs"]]
    st.dataframe(rows, hide_index=True, width="stretch")


# 页面每次重跑都从上方定义走到这里。先恢复控件状态，再按主导航与二级选项选择具体视图。
try:
    # 进入无需模型的页面时，保留本次浏览器会话中的选择，避免切回时悄悄改变模型。
    for key in ("provider", "allow_qwen4", "allow_glm", "typewriter", "mode", "doc_scope",
                "business_mode", "policy_mode", "company", "policy_query", "category"):
        if key in st.session_state:
            # 显式回写同名键，避免 Streamlit 在本轮没有绘制对应控件时自动清理其值。
            st.session_state[key] = st.session_state[key]
    name = None
    with st.container(key="navigation"):
        page = st.radio("功能", PAGES, horizontal=True, key="view", label_visibility="collapsed")
        if page == "我的文档":
            name = st.radio("文档工具", [*DOC_MODES, "文档管理"], horizontal=True, key="mode", label_visibility="collapsed")
        elif page == "企业知识库":
            name = st.radio("制度工具", ["智能问答", "制度浏览"], horizontal=True,
                            key="policy_mode", label_visibility="collapsed")
        elif page == "业务查询":
            name = st.radio("业务工具", ["快速查询", "智能查询"], horizontal=True,
                            key="business_mode", label_visibility="collapsed")
        elif page == "智能助手":
            name = page
    # 手动浏览与快查也关联对应模块的会话选择，但下面的页面分支不会进入 talk。
    mode = MODES.get(name) or {"制度浏览": "policy", "快速查询": "business"}.get(name)
    with st.sidebar:
        if name == "文档管理":
            brand()
            file_options()
        else:
            sid = sidebar(mode)
    if name == "文档管理":
        manage(api)
    elif name == "制度浏览":
        knowledge(api)
    elif name == "快速查询":
        business(api)
    elif page == "办事大厅":
        approvals(api, sid)
    elif page == "执行概览":
        metrics()
    else:
        with st.sidebar:
            if mode in ("policy", "business"):
                # 制度对话可以选择推理模型，业务对话固定走本地查询。这两个入口都不提供个人文档参数。
                config = model_options() if mode == "policy" else ("local", False)
                st.caption("仅查内置制度 · 不读取个人文档" if mode == "policy" else "本地只读查询 · 不调用模型")
                typing_option()
            else:
                config = document_options(mode, sid)
        # *config 将元组逐项传给位置参数。短元组只覆盖模型与许可，文档相关参数沿用默认值。
        talk(name, sid, *config)
except httpx.HTTPError:
    st.error("无法完成服务请求，请检查 V3 后端和端口。使用 run_app.ps1 启动前后端。")
except ValueError as exc:
    st.error(str(exc))
