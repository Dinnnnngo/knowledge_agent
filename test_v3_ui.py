# 从 AppTest 的控件操作读到服务端状态，再看完整返回后的逐字展示。此处不模拟浏览器布局或鼠标命中。
"""Streamlit 测试运行器通过实际 API 访问临时库，无云端调用。"""
from unittest import TestCase
import base64
import json
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
from streamlit.testing.v1 import AppTest
from src.ui.presentation import answer_chunks
from src.state.store import Store
from test_v3_live import serve


class Workspace(TestCase):
    # 为两个会话分别写入文档范围，切换历史应恢复各自选择，新会话应清空选择。
    def test_document_session_scope(self):
        # 这里只模拟索引清单和已有历史，不启动模型，不执行检索。
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp, serve(tmp) as client, \
                patch.dict("os.environ", KA_PORT=str(client.base_url.port)):
            db = Store(Path(tmp) / "workspace.sqlite3")
            ids = []
            for label in ("first", "second"):
                data = dict(name=label+".md", content=base64.b64encode(label.encode()).decode())
                key = client.post("documents", json=data).raise_for_status().json()["id"]
                ids.append(key)
                db.append(label, dict(question=label, answer=label, trace_id=label, elapsed=0, model="test",
                                      mode="qa", scope=[key], document=None, tools=[], sources=[], usage={},
                                      reason="final"))
            # 手写清单只为让页面识别两个可选 ID，未实际生成向量。
            (Path(tmp) / "chroma_db_app" / "active.json").write_text(json.dumps(dict(version="demo", files=ids)))
            ui = AppTest.from_file("workspace.py", default_timeout=40).run()
            ui.radio(key="view").set_value("我的文档").run()
            self.assertEqual(ui.multiselect(key="doc_scope").value, [ids[1]])
            next(w for w in ui.selectbox if w.label == "历史会话").set_value("first").run()
            self.assertEqual(ui.multiselect(key="doc_scope").value, [ids[0]])
            next(b for b in ui.button if b.label == "＋ 新建会话").click().run()
            self.assertEqual(ui.multiselect(key="doc_scope").value, [])
            self.assertFalse(ui.exception)

    # 跳过播放延迟，把分块重新拼接后逐字符比较，防止 Markdown 符号在展示过程中丢失。
    def test_reveal_preserves_markdown(self):
        with patch("src.ui.presentation.sleep"):
            self.assertEqual(list(answer_chunks("中文")), ["中", "文"])
            text = "### 报告\n\n**预算** · 八万元 [片段1]\n\n`code` ✅\n" * 100
            chunks = list(answer_chunks(text))
            self.assertEqual(len(chunks), 60)
            self.assertEqual("".join(chunks), text)

    # 把一轮已完成回答交给最小页面，反复运行仍只播放一次，同时保留引用信息。
    def test_reveal_once(self):
        script = """
import streamlit as st
from src.ui.presentation import render_turn
render_turn(dict(question="预算？", answer="八万元。[片段1]", model="qwen3.5:4b",
                 mode="qa", reason=st.session_state.get("reason","final"), elapsed=1,
                 document=None, sources=[dict(cited=True, source="预算.txt", text="八万元")],
                 trace_id="demo", tools=[], usage={}),
            animate=st.session_state.pop("reveal_trace",None)=="demo")
"""
        ui = AppTest.from_string(script)
        ui.session_state["reveal_trace"] = "demo"
        # wraps 让 mock 记录调用次数并委托真实函数执行，既能看行为又能看页面文本。
        with patch("src.ui.presentation.answer_chunks", wraps=answer_chunks) as chunks:
            ui.run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.chat_message[-1].markdown[0].value, "八万元。[片段1]")
            self.assertIn("引用 [片段1] 预算.txt", [t.value for t in ui.chat_message[-1].text])
            ui.run()
            ui.session_state["reason"] = "guard"
            ui.session_state["reveal_trace"] = "demo"
            ui.run()
            self.assertFalse(ui.exception)
            chunks.assert_called_once_with("八万元。[片段1]")

    # 从空库验证云端同意开关和文档按钮的可用性，再检查长文档提示中的预计批次。
    def test_empty_library_and_cloud_consent(self):
        # 假密钥只用于检查按钮状态，示例点击不得触发对话。
        with patch.dict("os.environ", DASHSCOPE_API_KEY="fake-ui-key"), \
                TemporaryDirectory(ignore_cleanup_errors=True) as tmp, serve(tmp) as client, \
                patch.dict("os.environ", KA_PORT=str(client.base_url.port)):
            ui = AppTest.from_file("workspace.py", default_timeout=40).run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.selectbox(key="provider").value, "qwen4")
            self.assertTrue(ui.chat_input[0].disabled)
            ui.checkbox(key="allow_qwen4").check().run()
            self.assertFalse(ui.chat_input[0].disabled)
            next(b for b in ui.button if "PO-1001" in b.label).click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(client.get("sessions").json(), [])
            ui.radio(key="view").set_value("我的文档").run()
            self.assertEqual(ui.radio(key="mode").value, "文档问答")
            self.assertTrue(ui.chat_input[0].disabled)
            self.assertTrue(any("构建索引" in i.value for i in ui.info))
            for mode in ("文档总结", "任务拆解", "风险提取"):
                ui.radio(key="mode").set_value(mode).run()
                self.assertFalse(ui.exception)
                self.assertTrue(next(b for b in ui.button if b.label == "生成" + mode).disabled)
            payload = base64.b64encode(("项目。" * 1600).encode()).decode()
            client.post("documents", json={"name":"测试.md","content":payload}).raise_for_status()
            ui.radio(key="mode").set_value("文档总结").run()
            self.assertTrue(any("4,800 字符" in c.value and "全文分析" in c.value for c in ui.caption))
            ui.selectbox(key="provider").set_value("local").run()
            self.assertTrue(any("分 3 批" in c.value and "4 次" in c.value for c in ui.caption))
            self.assertEqual(client.get("sessions").json(), [])

    # 沿六个模块操作真实接口，核对查单跳转、确认前后状态与新建会话效果。
    def test_approval_and_history(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp, serve(tmp) as client:
            with patch.dict("os.environ", KA_PORT=str(client.base_url.port)):
                ui=AppTest.from_file("workspace.py",default_timeout=40).run()
                self.assertFalse(ui.exception)
                ui.selectbox(key="provider").set_value("local").run()
                ui.chat_input[0].set_value("这笔订单谁审批？").run()
                self.assertFalse(ui.exception)
                self.assertEqual([m.name for m in ui.chat_message], ["user", "assistant"])
                self.assertIn("单号", ui.chat_message[-1].markdown[0].value)
                # 按可见标签触发页面操作并重跑，立刻检查脚本异常，便于定位失败步骤。
                def click(label):
                    next(b for b in ui.button if b.label == label).click().run()
                    self.assertFalse(ui.exception)
                self.assertEqual(tuple(ui.radio(key="view").options),
                                 ("智能助手", "企业知识库", "业务查询", "我的文档", "办事大厅", "执行概览"))
                ui.radio(key="view").set_value("企业知识库").run()
                self.assertEqual(ui.radio(key="policy_mode").value, "智能问答")
                ui.radio(key="policy_mode").set_value("制度浏览").run()
                ui.text_input(key="policy_query").set_value("采购金额满一万元，谁来审批？").run()
                for role in ["财务主管", "运营总监"]:
                    self.assertTrue(any(role in t.value for t in ui.markdown))
                ui.radio(key="view").set_value("业务查询").run()
                ui.text_input[0].set_value("po-1001")
                click("查询订单")
                self.assertIn("¥12,800", [m.value for m in ui.metric])
                click("前往办事大厅")
                self.assertEqual(ui.radio(key="view").value, "办事大厅")
                self.assertEqual(ui.text_input[0].value, "PO-1001")
                self.assertFalse(any(b.label == "确认通过" for b in ui.button))
                click("发起审批申请")
                click("确认通过")
                self.assertTrue(any("已通过" in t.value for t in ui.markdown))
                ui.radio(key="view").set_value("执行概览").run()
                self.assertEqual(len(ui.metric),4)
                click("＋ 新建会话")
                ui.radio(key="view").set_value("智能助手").run()
                self.assertFalse(ui.chat_message)

    # 在业务、制度和助手之间切换并新建会话，核对各自的对话历史及查询不会自动产生审批。
    def test_chat_tabs_and_sessions(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp, serve(tmp) as client, \
                patch.dict("os.environ", KA_PORT=str(client.base_url.port)):
            ui = AppTest.from_file("workspace.py", default_timeout=40).run()
            # 复用本用例中的 ui，按标签操作控件。断言每次重跑都正常后再检查具体内容。
            def click(label):
                next(b for b in ui.button if b.label == label).click().run()
                self.assertFalse(ui.exception)

            ui.toggle(key="typewriter").set_value(False).run()
            ui.radio(key="view").set_value("业务查询").run()
            ui.text_input[0].set_value("PO-1001")
            click("查询订单")
            click("询问这笔订单")
            self.assertEqual(ui.radio(key="business_mode").value, "智能查询")
            ui.chat_input[0].set_value("如果降低到9000元呢？").run()
            self.assertIn("部门经理", ui.chat_message[-1].markdown[0].value)
            sid = ui.session_state["current"]
            ui.radio(key="view").set_value("企业知识库").run()
            self.assertNotEqual(ui.session_state["current"], sid)
            self.assertFalse(ui.chat_message)
            ui.selectbox(key="provider").set_value("local").run()
            ui.chat_input[0].set_value("查询 PO-1001").run()
            self.assertIn("仅查询企业制度", ui.chat_message[-1].markdown[0].value)
            ui.radio(key="view").set_value("业务查询").run()
            self.assertEqual(ui.session_state["current"], sid)
            ui.chat_input[0].set_value("按实际金额谁审批？").run()
            self.assertIn("财务主管", ui.chat_message[-1].markdown[0].value)
            click("＋ 新建会话")
            self.assertFalse(ui.chat_message)
            ui.chat_input[0].set_value("这笔订单呢？").run()
            self.assertIn("单号", ui.chat_message[-1].markdown[0].value)
            next(w for w in ui.selectbox if w.label == "历史会话").set_value(sid).run()
            self.assertEqual(len(ui.chat_message), 4)
            self.assertEqual(client.post("approvals", json={"thread_id": sid}).json(), [])
