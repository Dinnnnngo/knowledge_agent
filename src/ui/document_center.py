# workspace 调用的文档界面。先读 manage 怎样通过 API 管理文件，再看多文件提交与单轮结果导出。
"""文档管理只经本机 API 读取元数据和预览。浏览及恢复不调用推理模型。"""
from datetime import datetime

import streamlit as st


# 把接口返回的 ISO 时间换成运行 Streamlit 的机器所在时区，返回表格显示文本。
def local_time(value):
    return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")


# 接收工作台提供的 api 函数，直接绘制目录、操作区与分页预览。持久变更由后端完成。
def manage(api):
    catalog = api("/documents/catalog")
    active = [row for row in catalog if not row["archived"]]
    archived = len(catalog) - len(active)
    st.header("文档管理")
    st.caption(f"{len(active)} 份可用　·　{sum(r['indexed'] for r in active)} 份已索引　·　{archived} 份已移除")
    # := 同时取值和判断。pop 取出即删除，让上一次操作的成功提示只出现一轮。
    if note := st.session_state.pop("file_notice", None):
        st.success(note)
    if not catalog:
        st.info("从侧栏上传并保存 PDF、TXT 或 Markdown 文件。")
        return
    bucket = st.radio("显示文档", ["可用文档", "已移除"], horizontal=True,
                      label_visibility="collapsed", key="file_bucket")
    removed = bucket == "已移除"
    # 字典按完整文档 ID 建索引。缩短的标识只用于显示，名称相同也不会选错对象。
    rows = {r["id"]: r for r in catalog if r["archived"] == removed}
    if not rows:
        st.info("这里还没有文件。" if removed else "可以从「已移除」恢复文件，或在侧栏上传新文件。")
        return
    st.dataframe([{"文件": r["name"], "标识": key[:6], "大小 (KiB)": round(r["size_bytes"]/1024, 2),
                   "上传时间": local_time(r["uploaded_at"]), "索引状态": r["status"]}
                  for key, r in rows.items()], hide_index=True, width="stretch")
    st.caption("历史文件的上传时间按文件时间估算。相同文件名可按标识区分。")
    # format_func 类似列表控件的显示回调。界面展示文件名和缩短的 ID，选中后返回的仍是完整键。
    key = st.selectbox("选择文档", list(rows), format_func=lambda i: f"{rows[i]['name']} · {i[:6]}",
                       key=f"inspect_{removed}")
    row = rows[key]
    action = "恢复" if removed else "移除"
    with st.expander(action + "文档", icon=":material/restore:" if removed else ":material/inventory_2:"):
        st.caption("若当前索引不包含此文档，恢复后需重建索引才能用于问答。" if removed else
                   "移除后不再用于新查询。原件、索引快照及历史回答会保留，可在「已移除」中恢复。")
        # 控件键同时绑定操作方向和文件 ID，切换文档后不会复用另一份文档的确认状态。
        confirm = st.checkbox(f"确认{action} {row['name']} · {key[:6]}", key=f"check_{removed}_{key}")
        if st.button("确认" + action, disabled=not confirm, key=f"change_{removed}_{key}"):
            api("/documents/archive", dict(document_id=key, archived=not removed, confirm=confirm))
            # 先将提示存入会话，再从脚本顶部重跑。新目录来自后端，旧页面不会继续预览已移除文件。
            st.session_state.file_notice = f"已{action} {row['name']}"
            st.rerun()
    if removed:
        return
    choice = st.segmented_control("查看内容", ["解析正文", "切分片段"], default="解析正文",
                                  label_visibility="collapsed", selection_mode="single")
    kind = "chunks" if choice == "切分片段" else "text"
    # 每个文件和预览类型独立记录翻页位置。界面页号与下方标出的 PDF 页码含义不同。
    cursor = f"page_{key}_{kind}"
    page = st.session_state.get(cursor, 1)
    try:
        data = api("/documents/preview", dict(document_id=key, kind=kind, page=page))
    except ValueError as exc:
        # 高页码失败先退回第一页，第一页仍失败则显示错误，防止无限重跑。
        if page > 1:
            st.session_state[cursor] = 1
            st.rerun()
        st.warning(str(exc))
        return
    st.caption(f"{data['origin']}　·　共 {data['total']} 条　·　第 {page}/{data['pages']} 页")
    with st.container(border=True, height=355):
        for item in data["items"]:
            label = "片段" if kind == "chunks" else "正文"
            suffix = f"　·　PDF 第 {item['page']} 页" if item.get("page") else ""
            st.caption(f"{label} {item['number']}{suffix}")
            st.text(item["text"])
    if data["pages"] > 1:
        st.number_input("跳转至预览页", min_value=1, max_value=data["pages"], key=cursor)


# 按模式、有序文件范围与预估结果绘制表单。仅解锁且点击时返回操作名和重点，否则返回空串。
def multi_form(mode, preview, scope, locked, sid):
    if not scope or len(scope) < 2:
        st.info("请在侧栏按顺序选择 2 至 4 份文档。无需构建索引。")
    elif preview:
        st.caption(f"{len(scope)} 份文档　·　{preview['chars']:,} 字符　·　{preview['parts']} 批"
                   f"　·　预计 {preview['calls']} 次模型请求，未含纠错与重试")
        with st.expander("核对分析范围"):
            for item in preview["files"]:
                st.text(f"{item['source']}　·　{item['chars']:,} 字符　·　{item['parts']} 批")
    if locked:
        st.caption("请勾选云端许可，或切换到本地模型。")
    title = "联合总结" if mode == "joint" else "文档对比"
    # 用模式和会话号区分输入框，避免联合总结的关注重点串到对比任务。
    focus = st.text_input("重点关注（可选）", placeholder="例如预算、交付日期和验收条件",
                          key=f"focus_{mode}_{sid}", max_chars=440)
    if st.button("生成" + title, type="primary", disabled=locked or not preview):
        return title + " " + focus
    return ""


# 接收一条历史结果，生成可下载的 Markdown 字符串。原始问题、回答和实际引用一起保留。
def markdown_report(row):
    """保留片段原编号，引用随正文导出，不导出其他会话或候选段落。"""
    parts = ["# " + row["question"], row["model"]]
    if row.get("document"):
        parts.append("文档　" + row["document"])
    parts.append(row["answer"])
    # 先编号再过滤，保证正文中的片段号依旧指向原证据，即使导出的编号不连续。
    for i, item in enumerate(row["sources"], 1):
        if item["cited"]:
            page = f" · 第 {item['page']} 页" if item.get("page") else ""
            parts.append(f"### [片段{i}] {item['source']}{page}\n\n> " + item["text"].replace("\n", "\n> "))
    return "\n\n".join(parts) + "\n"
