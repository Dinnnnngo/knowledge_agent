# 早期 app.py 的 Streamlit 设置入口。先看 settings 如何构造 Selection，再读 _details 与 refresh 的统计回显。
# V3 的可选提供方由 service.api 返回，推理请求由 ChatService 创建选择，不能用这里的菜单推断 V3 可选项。
"""模型选择只在当前 Streamlit 会话生效。禁止把密钥放进共享缓存、统计或会话历史。"""
import streamlit as st

from src.llm.credentials import configured_key
from src.llm.cloud import CloudError, MODELS
from src.llm.model import get_chat_model, require_text
from src.llm.selection import Selection, Usage, use_model


# 根据本次选择及其累计 Usage 生成说明文本，单独标明未上报的次数，避免把部分用量当作完整账单。
def _details(choice):
    provider = choice.provider
    usage = choice.usage
    lines = [f"{choice.label} · 本会话 {usage.calls} 次模型请求"]
    if usage.calls:
        lines.append(f"已报告输入 {usage.input_tokens} / 输出 {usage.output_tokens} Token")
        if usage.reported < usage.calls:
            lines.append(f"{usage.calls - usage.reported} 次用量未知，未计入估算")
        if provider in {"qwen", "qwen4"} and usage.reported:
            lines.append(f"按标价估算 ¥{usage.list_cost(provider):.5f}，未扣赠额或折扣")
        elif provider == "glm":
            lines.append("免费型号，实际额度与限流以智谱控制台为准")
        if usage.retries:
            lines.append(f"额外网络重试 {usage.retries} 次，等待 {usage.wait_s} 秒")
        lines.append(f"累计处理 {usage.elapsed:.1f} 秒（含工具和检索）")
    if usage.timings:
        lines.append("最近一次（秒，分项可能重叠）")
        lines.extend(f"{name} {seconds:.3f}" for name, seconds in usage.timings.items())
    return "  \n".join(lines)


# 每次页面重跑时读取控件和当前会话统计，返回模型选择与刷新函数。调用方可在一次生成后更新原来的统计位置。
def settings():
    # 仅预选模型，发送许可仍由用户在此会话勾选，不因配置了密钥自动发送。
    cloud = st.toggle("使用云端模型", value=bool(configured_key("qwen4")), key="cloud_enabled")
    # setdefault 在键不存在时插入初值，后续按提供方复用会话中的统计对象，切换平台不会把两者的用量加在一起。
    totals = st.session_state.setdefault("chat_usage", {})
    if not cloud:
        choice = Selection(usage=totals.setdefault("local", Usage()))
    else:
        labels = {"glm": "智谱 · GLM-4.7-Flash", "qwen": "阿里云百炼 · Qwen3.8-Flash",
                  "qwen4": "阿里云百炼 · Qwen4-35B-A3B"}
        provider = st.selectbox("云端平台", ["qwen4", "glm", "qwen"], key="cloud_provider", format_func=labels.get)
        if provider == "glm":
            st.caption("使用智谱「模型标准 API」密钥。免费模型可能限流。")
        else:
            st.warning("使用百炼北京地域密钥。可能收费，请先确认免费额度并开启“用完即停”。")
        # 不同平台使用不同控件，切换时不把旧密钥交给另一家。仅在本机受信任的页面输入。
        key = st.text_input("API Key（仅本次会话）", type="password", key=f"key_{provider}")
        saved = configured_key(provider)
        if saved:
            st.caption("已配置当前模型密钥，留空使用本机配置。输入可临时覆盖。")
        st.caption("问题、相关原文及来源、分析所选的全文或工具结果可能发送至所选平台。"
                   "建库与向量检索仍在本机。云端失败不会自动换模型。")
        consent = st.checkbox(f"同意发送至 {MODELS[provider]} 并接受可能的费用", key=f"agree_{provider}")
        choice = Selection(provider, key.strip() or saved, consent, totals.setdefault(provider, Usage()),
                           on_retry=st.warning if provider == 'glm' else None)
        if st.button("测试连接", disabled=not choice.ready, help="向当前云端发送固定问候，不读取文档，可能消耗额度。"):
            try:
                with st.spinner("测试云端连接…"), use_model(choice):
                    require_text(get_chat_model(temperature=0).invoke("请只回答：连接正常"))
                st.success("云端已返回正文。")
            except CloudError as exc:
                st.error(str(exc))
            except Exception:
                st.error("未获得有效响应，请检查密钥、网络与模型权限。")
        if not choice.ready:
            st.info("请先勾选同意发送，也可关闭云端模式。" if choice.api_key else
                    "填写密钥并同意发送后才能生成，也可关闭云端模式。")
    slot = st.empty()

    # 内部函数捕获占位组件和 choice，调用时重新读取统计并覆盖同一位置，不会重新触发测试连接。
    def refresh():
        slot.caption(_details(choice))

    refresh()
    return choice, refresh
