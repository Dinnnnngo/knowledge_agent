# 旧版 app.py 基础回归，unittest 调用 test_ 方法并报告断言失败。V3 工作台的页面回归见 test_v3_ui.py。
# 先读上传和空正文用例，再跟 AppTest 到 app.py，观察组件操作触发的脚本重跑。
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
from streamlit.testing.v1 import AppTest
from src.llm.model import require_text
from src.rag import library
from src.ingest.loader import load_document


class TestApp(unittest.TestCase):
    # 用相同字节、不同文件名验证去重，再确认无效上传不会出现在文档列表中。
    def test_upload_and_empty(self):
        # 两个上下文按相反顺序退出。先恢复模块变量 ROOT，再清理临时目录，避免触碰应用索引。
        with TemporaryDirectory() as folder, patch.object(library, "ROOT", Path(folder)):
            first = library.save_upload("a.md", b"hello")
            self.assertEqual(first, library.save_upload("copy.md", b"hello"))
            with self.assertRaises(ValueError):
                library.save_upload("empty.txt", b"  ")
            self.assertEqual(library.uploads(), [first])
            with self.assertRaises(ValueError):
                # 临时目录尚未建库。预期在向量检索前抛错，不依赖真实模型。
                library.search("query")

    # 用只有 content 属性的对象模拟空白消息，验证 require_text 的失败路径。
    def test_empty_answer(self):
        with self.assertRaises(ValueError):
            require_text(SimpleNamespace(content="  "))

    # AppTest 在进程内执行页面。这里检查入口和模式切换，不断言模型生成质量。
    def test_page(self):
        with TemporaryDirectory() as folder, patch.object(library, "ROOT", Path(folder)):
            app = AppTest.from_file("app.py").run(timeout=60)
            self.assertFalse(app.exception)
            # 这里锁定的是旧页面的五项单选菜单，不能据此判断 workspace.py 的六模块导航。
            self.assertEqual(app.radio[0].options, ["知识问答", "文档总结", "任务拆解", "风险提取", "智能助手"])
            # 索引 0 选定第一个单选控件，set_value 设值后要再 run 才能观察新页面。
            app.radio[0].set_value("文档总结").run()
            self.assertFalse(app.exception)
