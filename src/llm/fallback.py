# 早期 app.py 和 agent.panel 的 Streamlit 手动回退。先看 local_retry 如何挂接按钮，再看 _switch 如何把请求留给下次重跑。
# V3 服务层的同模型网络重试另见 cloud._generate，两条路径的触发条件不同。
"""只在用户点击时重放失败请求，绑定当时的问题、文件、单号和索引版本。"""
import streamlit as st


# 按钮回调在页面重跑前关闭云选项，把失败上下文移动到一次性槽位，避免在多次重跑中重复提交。
def _switch():
    st.session_state.cloud_enabled = False
    st.session_state.retry_once = st.session_state.pop("failed_cloud")


# 根据当前上下文决定是否显示按钮。返回 True 表示调用方可以重放一次，pop 取出时即消费，切换文件后旧请求不会匹配。
def local_retry(context, *, failed=False):
    if failed:
        st.session_state.failed_cloud = context
    if st.session_state.get("failed_cloud") == context:
        st.button("用本地模型重试", on_click=_switch)
    else:
        st.session_state.pop("failed_cloud", None)
    return st.session_state.pop("retry_once", None) == context
