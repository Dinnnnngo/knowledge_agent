# 保留的旧版 Streamlit 入口。先读侧栏建库，再看助手和四路工作流如何在本进程执行。
# V3 的 run_app.ps1 通过 launch.py 启动 workspace.py 和独立 API。阅读六模块界面请从 workspace.py 开始。
# 可把一次点击类比为 C++ 界面事件。区别在于 Streamlit 通常从头重跑脚本，局部变量随本次运行重建。
from urllib.error import URLError
from urllib.request import urlopen
import json
import streamlit as st
import httpx

from src.chains.qa import cited_indices
from src.llm.fallback import local_retry
from src.llm.settings_panel import settings
from src.llm.selection import use_model
from src.llm.cloud import CloudError
from src.agent.panel import render_assistant
from src.agent.documents import document_error

from src.graph.workflow import build_workflow
from src.rag import library
from src.utils.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_EMBED_MODEL

st.set_page_config(page_title="企业知识库", layout="wide")
st.title("企业知识库")
# 前四项按原 intent 进入 LangGraph。助手有独立的工具循环，不能作为第五个 intent 交给旧图。
modes = {"知识问答": "qa", "文档总结": "summary", "任务拆解": "task", "风险提取": "risk", "智能助手": "agent"}
label = st.radio("工作区", modes.keys(), horizontal=True)
mode = modes[label]
# with 把内部控件放进侧栏。这里直接调用 library 完成文件和索引操作，尚未进入 LangGraph。
with st.sidebar:
    st.header("Knowledge Agent")
    choice, refresh_usage = settings()
    try:
        # 读取 Ollama 已登记的模型名，3 秒超时只作用于状态探测。模型存在也可能在实际推理时失败。
        with urlopen(OLLAMA_BASE_URL + "/api/tags", timeout=3) as response:
            names = {m["name"] for m in json.load(response)["models"]}
        # 集合差集留下“需要但本机缺少”的名称。警告只用于提示，生成按钮另有启用条件。
        missing = ({OLLAMA_EMBED_MODEL} if choice.provider != "local" else {OLLAMA_MODEL, OLLAMA_EMBED_MODEL}) - names
        if missing:
            st.warning("缺少模型：" + "、".join(sorted(missing)))
        else:
            st.success("本地模型已就绪" if choice.provider == "local" else "本地向量模型已就绪")
    except (ValueError, KeyError, TypeError):
        st.warning("本地 Ollama 状态响应异常，暂时无法核对模型列表。")
    except (OSError, URLError):
        st.warning("无法连接本地 Ollama。建库、检索与本地生成需启动 ollama serve。")
    files = st.file_uploader("添加文档", type=["pdf", "txt", "md"], accept_multiple_files=True)
    # 重跑时上传控件可能再次交回相同文件。save_upload 用内容指纹去重，每个文件单独捕获异常。
    for file in files:
        try:
            library.save_upload(file.name, file.getvalue())
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"{file.name} 上传失败：{exc}")
    # 重新从磁盘列举路径，所以下次启动也能找到已保存文件。上传成功与完成索引是两个状态。
    paths = library.uploads()
    for path in paths:
        st.text(path.name)
    if st.button("构建 / 重建知识库", disabled=not paths):
        try:
            with st.spinner("正在加载、切分并写入向量索引…"):
                library.rebuild(paths)
        except Exception as exc:
            st.error(f"建库失败：{exc}")
    # 建库按钮处理完再读活动版本。失败时仍可能读到旧版本，让用户继续查询上一次成功建成的库。
    info = library.active()
    if info:
        st.caption(f"已索引 {len(info['files'])} 份文档 · {info['chunks']} 个片段")
        # 父目录名是内容哈希。比较集合可忽略上传顺序，识别磁盘文件与活动版本清单的差异。
        if set(info["files"]) != {p.parent.name for p in paths}:
            st.info("有新文档待建库")
    else:
        st.caption("尚未建库")

    if mode == "agent":
        st.divider()
        # 只从已上传文件中选，索引和单文档分析彼此独立。多文件时不替用户猜选哪一份。
        # 空列表时组件会记住 None。首次上传后在创建控件前同步唯一选项，避免仍显示未选择。
        if len(paths) == 1:
            st.session_state.assistant_file = paths[0]
        elif st.session_state.get("assistant_file") not in paths:
            st.session_state.assistant_file = None
        selected = st.selectbox(
            "助手分析文档", paths, index=None,
            placeholder="请选择一份文档" if paths else "请先添加文档",
            format_func=lambda p: f"{p.name} · {p.parent.name[:6]}",
            key="assistant_file",
        )
        st.caption("总结、拆解、风险只读所选文件。问答检索已建库的全部文档。")
        st.divider()
        st.caption("星湾采购演示 · 独立虚构数据")
        st.code("PO-1001   ·   PO-1002", language=None)

if mode == "agent":
    render_assistant(selected, choice, info.get("version"))
    st.stop()

if mode == "qa":
    question = st.text_input("输入问题", max_chars=500)
    path = None
    # 这里只判断清单和非空问题。库文件是否存在、Embedding 名称是否匹配由 library.search 复核。
    ready = bool(info and question.strip())
else:
    question = label
    # lambda 仅决定显示标签，控件返回的仍是 Path。哈希前缀帮助区分同名文件。
    path = st.selectbox("选择文档", paths, format_func=lambda p: f"{p.name} · {p.parent.name[:6]}")
    ready = bool(path)
context = (mode, question, path, info.get("version"))
generate = st.button("生成" + label, disabled=not (ready and choice.ready), type="primary")
if generate:
    st.session_state.pop("failed_cloud", None)
retry = local_retry(context)
if generate or (retry and ready and choice.provider == "local"):
    try:
        with st.spinner(f"{choice.label} 处理中…"), use_model(choice):
            # dict(...) 构造图的初始状态，invoke 执行到 END 后返回合并的状态字典。
            # QA 中 str(path) 是字符串 "None"，该分支跳过文档加载，因此不会尝试打开这个路径。
            result = build_workflow().invoke(dict(user_query=question, intent=mode, file_path=str(path)))
        subject = question if mode == "qa" else f"{path.name} · {path.parent.name[:6]}"
        # 按功能保存一个成功快照。把主题和来源一起存下，避免换了文档后用新文件名解释旧答案。
        # 缺键或值为 None 时用空列表。赋值放在 invoke 成功后，异常时仍能看到上次成功结果。
        st.session_state[f"latest_{mode}"] = (subject + " · " + choice.label, result["result"], result.get("retrieved_docs") or [])
    # 先捕获具体超时，再兜底处理其他异常。这里由用户重新点击生成，与链内部的输出校验重试分开。
    except CloudError as exc:
        st.error(str(exc))
        local_retry(context, failed=True)
    except httpx.TimeoutException:
        st.error("连接或等待本地模型响应超时。请检查 Ollama 状态后再次点击生成。")
    except Exception as exc:
        st.error(f"处理失败：{exc}" if choice.provider == "local" else document_error(exc)["message"])
    finally:
        refresh_usage()

# 回显在按钮判断外，切换功能触发重跑也能读取。会话快照不会像 Chroma 索引那样跨进程持久化。
saved = st.session_state.get(f"latest_{mode}")
if saved:
    # 元组解包顺序要与写入时相同。选择新文件后，标题仍标识生成这份结果时的输入。
    subject, answer, docs = saved
    st.caption(f"最近一次成功结果 · {subject}")
    st.markdown(answer)
    cited = cited_indices(answer, len(docs))
    # 先列引用，再列其他候选。每次都从原始 docs 开始编号，分组后再编号会让答案指向错误原文。
    for is_cited, heading in [(True, "答案引用"), (False, "其他检索结果")]:
        # 列表推导保留 (编号, 文档) 对。第一轮留下在 cited 集合中的项，第二轮留下其余项。
        group = [(i, doc) for i, doc in enumerate(docs, 1) if (i in cited) == is_cited]
        if group:
            st.caption(heading)
        for i, doc in group:
            meta = doc.metadata
            # PDF 页码已在建库时转换过。文本文件没有 page 键，直接显示文件名。
            page = f" · 第 {meta['page']} 页" if "page" in meta else ""
            with st.expander(f"[片段{i}] {meta['source']}{page}", expanded=is_cited):
                st.text(doc.page_content)
