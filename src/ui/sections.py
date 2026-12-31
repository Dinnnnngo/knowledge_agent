# workspace 按导航状态调用这些页面。先读跳转回调，再从业务快查跟到审批表单、人工决定和审计记录。
"""独立业务页面。通过工作台注入的 HTTP 客户端调用后端，页面跳转本身不提交任何申请。"""
import streamlit as st
from src.ui.document_center import local_time


# 按钮回调把目标页面和可选单号写入会话。Streamlit 下次执行脚本时才根据 view 选择界面。
def navigate(page, order=None):
    st.session_state.view = page
    if page == "企业知识库":
        st.session_state.policy_mode = "制度浏览"
    if order:
        st.session_state.pending_order = order


# 快查结果转入业务对话时只记录单号，后续问题仍需后端读取实际金额与状态。
def ask_order(order_id):
    st.session_state.business_mode = "智能查询"
    st.session_state.selected_order = order_id


# 在命名容器内直接绘制标题与范围说明，供不同业务页共用样式。
def heading(title, note):
    with st.container(key="section_title"):
        st.header(title)
        st.caption(note)


# 用 api 获取制度目录并按企业分组显示。问题和企业传给服务端筛选，分类再在页面过滤。
def knowledge(api):
    rows = api("/policies")
    # dict.fromkeys 按首次出现顺序去重，使企业和分类选项次序与目录保持一致。
    companies = list(dict.fromkeys(r["company"] for r in rows))
    categories = list(dict.fromkeys(r["category"] for r in rows))
    heading("企业知识库", f"{len(companies)} 家演示企业 · {len(rows)} 条制度原文 · 本地查询，不读取上传文件")
    left, right = st.columns([1, 3], vertical_alignment="bottom")
    # *companies 展开列表元素，在真实选项前加上“全部企业”，请求时再转换成空字符串。
    company = left.selectbox("企业", ["全部企业", *companies], key="company")
    query = right.text_input("查询制度", placeholder="例如，采购金额满一万元，谁来审批？", max_chars=500,
                             key="policy_query")
    st.session_state.setdefault("category", "全部")
    category = st.pills("分类", ["全部", *categories], label_visibility="collapsed",
                        key="category")
    if query.strip() or company != "全部企业":
        rows = api("/policies/search", dict(company="" if company == "全部企业" else company, question=query))
    if category and category != "全部":
        rows = [r for r in rows if r["category"] == category]
    if not rows:
        st.info("没有匹配的制度原文，无法确认。请调整企业、分类或查询内容。")
        return
    st.caption(f"匹配 {len(rows)} 条原文 · 请核对所属企业，条款未说明的情况无法确认")
    for company in companies:
        group = [r for r in rows if r["company"] == company]
        if not group:
            continue
        with st.container(border=True):
            st.subheader(company)
            for i, row in enumerate(group):
                if i:
                    st.divider()
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.badge(row["category"], color="blue")
                    st.caption(row["source"])
                st.write(row["text"])


# 只读快查通过注入的 api 获取单据与适用制度，并按当前源订单状态提供跳转按钮。
def business(api):
    heading("业务查询", "星湾采购单 · 只读查询本地演示数据库，无需调用模型")
    if "lookup_key" not in st.session_state:
        st.session_state.lookup_key = st.session_state.get("lookup_result", {}).get("order_id", "")
    # 表单把输入变更集中到点击提交时处理，避免每输入一个字符都查询一次。
    with st.form("order_lookup"):
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        key = left.text_input("采购单号", placeholder="例如 PO-1001", max_chars=40, key="lookup_key")
        submit = right.form_submit_button("查询订单", type="primary", width="stretch")
    st.caption("可用示例　PO-1001　·　PO-1002　·　PO-1003")
    if submit:
        # 先清除旧结果，确保查新单失败时不会把旧卡片误认成刚查到的订单。
        st.session_state.pop("lookup_result", None)
        st.session_state.lookup_result = api("/orders/lookup", {"order_id": key.strip()})
    elif previous := st.session_state.get("lookup_result"):
        # 审批决定和演示重置均会改变状态，返回页面时不沿用旧卡片的金额或状态。
        st.session_state.lookup_result = api("/orders/lookup", {"order_id": previous["order_id"]})
    row = st.session_state.get("lookup_result")
    if not row:
        return
    with st.container(border=True):
        st.subheader(row["order_id"])
        amount, status, role = st.columns(3)
        amount.metric("采购金额", f"¥{row['amount_yuan']:,}")
        status.metric("源订单状态", row["status"])
        role.metric("制度审批人", row["approver"])
        st.divider()
        st.caption("审批依据 · " + row["source"])
        st.write(row["evidence"])
        # on_click 传函数对象，args 传位置参数元组。此处若写成 ask_order(...) 会在绘制按钮时执行。
        st.button("询问这笔订单", icon=":material/chat:", on_click=ask_order, args=(row["order_id"],))
        if row["status"] == "待审批":
            st.button("前往办事大厅", icon=":material/arrow_forward:", on_click=navigate,
                      args=("办事大厅", row["order_id"]))
            st.caption("仅带入单号。在办事大厅人工通过或驳回后，模拟订单状态才会更新。")
        else:
            st.button("查看审批记录", on_click=navigate, args=("办事大厅", row["order_id"]))


# 按会话号 sid 展示申请、接收人工选择，写入与恢复都交给审批接口，页面只显示返回状态。
def approvals(api, sid):
    heading("办事大厅", "采购审批 · 仅处理本会话的申请。人工决定会同步更新本机模拟订单。")
    if notice := st.session_state.pop("approval_notice", None):
        st.success(notice)
    history = api("/history", {"thread_id": sid, "mode": "agent"})
    previous = history[-1].get("order_id") if history else None
    key = "order_" + sid
    # 跨页带入单号用 pop 只消费一次，之后允许用户编辑。不同会话分开保存输入框状态。
    if order := st.session_state.pop("pending_order", None):
        st.session_state[key] = order
    if key not in st.session_state:
        st.session_state[key] = previous or ""
    st.caption("星湾采购单 · 演示单号 PO-1001、PO-1003")
    with st.form("apply_" + sid):
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        order = left.text_input("采购单号", placeholder="请输入采购单号", key=key, max_chars=40)
        submit = right.form_submit_button("发起审批申请", type="primary", width="stretch")
    if submit:
        try:
            # 发起申请仅请求后端进入审批流程。已处理的订单可能返回终态，不能假定一定需要再决定。
            draft = api("/approvals/start", dict(thread_id=sid, order_id=order.strip().upper()))
            if draft["status"] != "pending":
                st.session_state.approval_notice = "这笔订单已有审批结果。如需再次演示，请先在下方重置。"
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    rows = api("/approvals", dict(thread_id=sid))
    actor = st.text_input("操作人", value="演示审批人", max_chars=40, key="operator",
                          help="手动填写，仅用于本机审批和重置记录，不验证身份。")
    if not rows:
        st.info("当前会话尚无申请。可从侧栏历史会话找回以前的申请。")
    for row in rows:
        with st.container(border=True):
            label = {"pending": "等待人工决定", "approved": "已通过", "rejected": "已驳回"}[row["status"]]
            st.markdown(f"**{row['order_id']}　·　¥{row['amount_yuan']:,}　·　{label}**")
            st.caption("审批岗位 · " + row["approver"] + "　·　" + row["source"])
            st.text(row["evidence"])
            st.caption(f"申请于 {local_time(row['created_at'])}　·　编号 {row['request_id'][:8]}")
            if row["status"] == "pending":
                # zip 把两列分别与布尔决定配对。控件键含完整申请号与操作方向，区分同屏多个申请。
                for col, accept in zip(st.columns(2), [True, False]):
                    if col.button("确认通过" if accept else "驳回申请", key=row["request_id"] + str(accept),
                                  disabled=not actor.strip(), type="primary" if accept else "secondary"):
                        # 把会话号、申请号和人工决定送回后端恢复对应流程。操作人仅供记录，不是登录凭证。
                        api("/approvals/decide", dict(thread_id=sid, request_id=row["request_id"],
                                                      approve=accept, actor=actor.strip()))
                        st.session_state.approval_notice = f"{row['order_id']} 已更新，可在业务查询中核对。"
                        st.rerun()
            else:
                st.text(f"操作人　{row['actor']}　·　{local_time(row['decided_at'])}")
    audit_panel(api, sid, actor, order.strip().upper())


# 用选中单号初始化审计视图。查询跨度覆盖多个会话，重置还需当前会话、操作人和人工确认。
def audit_panel(api, sid, actor, selected):
    st.subheader("审批记录与演示重置")
    st.caption("按单号查看本机所有会话的记录。旧版决定缺少操作日志，请在原会话核对。")
    orders = ["PO-1001", "PO-1003", "PO-1002"]
    target = st.selectbox("查看订单", orders, index=orders.index(selected) if selected in orders else 0,
                          key=f"audit_{selected}_{sid}")
    current = api("/orders/lookup", {"order_id": target})
    st.caption(f"{target}　·　当前状态　{current['status']}")
    events = api("/approvals/audit", {"order_id": target})
    if events:
        labels = {"submitted": "提交", "approved": "通过", "rejected": "驳回", "reset": "重置"}
        st.dataframe([{"时间": local_time(e["created_at"]), "操作": labels[e["action"]],
                       "操作人": e["actor"], "状态变化": e["before_status"] + " → " + e["after_status"],
                       "申请编号": e["request_id"][:8]} for e in events], hide_index=True, width="stretch")
    # 从后端获取可重置的申请号，再绑定到确认框与提交参数，避免复用上一笔的确认。
    rid = api("/approvals/reset-candidate", {"order_id": target})["request_id"]
    if target == "PO-1002" or not rid:
        return
    with st.expander("重置演示订单"):
        st.caption("仅限已处理的演示订单。恢复为待审批后可重新申请，所有历史决定和日志都将保留。")
        confirm = st.checkbox(f"确认将 {target} 恢复为待审批 · 申请 {rid[:8]}", key=f"reset_{rid}_{sid}")
        if st.button("确认重置", key="replay_" + rid, disabled=not confirm or not actor.strip()):
            api("/approvals/reset", dict(thread_id=sid, order_id=target, actor=actor.strip(),
                                         confirm=confirm, request_id=rid))
            st.session_state.approval_notice = f"{target} 已恢复为待审批，可重新发起申请。"
            st.rerun()
