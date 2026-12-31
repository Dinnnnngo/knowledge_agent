# unittest 从 file_manager 的管理接口追到 library 持久化。先看同名样本，再看移除、恢复和分页。
"""临时库验证文档生命周期。向量使用固定假值，Chroma、BM25 和磁盘分页真实运行。"""
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document

from src.rag import hybrid, library, vectorstore
from src.service.file_manager import FileManagerError, catalog, preview, set_archived
from test_document_scope import FakeEmbeddings


class FileManagement(TestCase):
    # 每条用例创建独立目录与两份同名异文文件，复用范围测试的假向量以隔离模型差异。
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True)))
        self.enterContext(patch.object(library, "ROOT", self.root))
        self.enterContext(patch.dict("os.environ", ANONYMIZED_TELEMETRY="False"))
        self.enterContext(patch.object(vectorstore, "get_embeddings", return_value=FakeEmbeddings()))
        self.a = library.save_upload("同名.md", "甲预算一万元".encode())
        self.b = library.save_upload("同名.md", "乙预算二万元".encode())
        self.key, self.other = self.a.parent.name, self.b.parent.name

    # 串联目录、确认、移除与恢复，核对内容 ID、文件时间和原件保留，以及换名重传的去重行为。
    def test_lifecycle(self):
        files = {r["id"]: r for r in catalog()}
        self.assertEqual(set(files), {self.key, self.other})
        self.assertEqual(files[self.key]["size_bytes"], len(self.a.read_bytes()))
        self.assertIsNotNone(datetime.fromisoformat(files[self.key]["uploaded_at"]).tzinfo)
        self.assertFalse(files[self.key]["indexed"])
        # 字符串和整数都可能在条件表达式中为真，但确认必须是布尔值 True 本身。
        for confirm in (False, "true", 1):
            with self.assertRaises(FileManagerError):
                set_archived(self.key, True, confirm)
        self.assertFalse(library.archived_ids())
        set_archived(self.key, True, True)
        self.assertEqual(library.uploads(), [self.b])
        self.assertTrue(self.a.is_file())
        self.assertTrue(next(r for r in catalog() if r["id"] == self.key)["archived"])
        # 换名仍有相同的内容标识，应先显式恢复，不能靠重传绕过移除清单。
        with self.assertRaises(library.ArchivedError):
            library.save_upload("copy.txt", self.a.read_bytes())
        with self.assertRaises(FileManagerError):
            preview(self.key)
        set_archived(self.key, False, True)
        self.assertEqual(self.a, library.save_upload("copy.txt", self.a.read_bytes()))

    # 逐个检索模式检查移除立即生效，再验证重建仅纳入可见文档且保留原快照。
    def test_archive_all_search_modes(self):
        library.rebuild([self.a, self.b])
        old = library.active()
        set_archived(self.key, True, True)
        for mode in hybrid.MODES:
            self.assertEqual([d.metadata["document_id"] for d in library.search("预算", mode=mode)],
                             [self.other])
            # 指定范围中只要含有已移除的 ID，整次检索都应失败，避免用户误以为查过全部材料。
            with library.use_scope([self.key, self.other]), self.assertRaises(library.ScopeError):
                library.search("预算", mode=mode)
        set_archived(self.other, True, True)
        with self.assertRaises(library.ScopeError):
            library.search("预算")
        with self.assertRaises(library.ScopeError):
            library.rebuild([self.a])
        self.assertEqual(library.active(), old)
        set_archived(self.key, False, True)
        self.assertEqual(library.search("预算")[0].page_content, "甲预算一万元")
        library.rebuild([self.a, self.b])
        # 此次重建已经排除了第二份文件。稍后恢复原件并不会把它补回当前版本。
        self.assertEqual(library.active()["files"], [self.key])
        self.assertTrue((self.root / old["version"] / hybrid.INDEX).is_file())
        set_archived(self.other, False, True)
        self.assertFalse(next(r["indexed"] for r in catalog() if r["id"] == self.other))

    # 检查已索引文件分页使用存储片段、连续编号和原 PDF 页码，未索引文件则走临时切分。
    def test_index_preview(self):
        # 模拟加载器返回 PDF 第四页。实际建库后必须读存储的片段，不能拿重新切分冒充。
        page = Document(page_content="预算" * 1600, metadata={"page": 3})
        with patch.object(library, "load_document", return_value=[page]):
            library.rebuild([self.a])
        # 把预览模块里的加载器改为一调用就抛错，能直接暴露错误地重新读取原文的实现。
        with patch("src.service.file_manager.load_document", side_effect=AssertionError):
            first = preview(self.key, "chunks")
            second = preview(self.key, "chunks", 2)
            self.assertIn("实际片段", first["origin"])
            self.assertEqual(second["items"][0]["page"], 4)
            self.assertEqual(second["items"][0]["number"], len(first["items"]) + 1)
            self.assertEqual(first["total"], library.active()["chunks"])
        self.assertIn("预览", preview(self.other, "chunks")["origin"])

    # 将所有预览页按顺序拼回正文，再验证越界页、错误类型和伪造路径都无法获取内容。
    def test_page_validation(self):
        text = "星桥甲乙" * 2000
        path = library.save_upload("示例.txt", text.encode())
        key = path.parent.name
        pages = preview(key)["pages"]
        self.assertGreater(pages, 1)
        # 两层推导式先遍历页号，再依次提取这一页的各个文本块，不改变展示顺序。
        blocks = [b["text"] for i in range(1, pages+1) for b in preview(key, "text", i)["items"]]
        self.assertEqual("".join(blocks), text)
        for args in [(key,"text",0), (key,"text",pages+1), (key,"other",1), ("../file","text",1)]:
            with self.assertRaises(FileManagerError):
                preview(*args)

    # 在临时目录构造旧索引和损坏的移除清单。无法确认可见性时必须拒绝查询，避免泄露已移除文档。
    def test_legacy_and_damaged_registry(self):
        old = self.root / "legacy"
        old.mkdir()
        (old / "chroma.sqlite3").touch()
        (self.root / "active.json").write_text(json.dumps({"version":"legacy"}))
        set_archived(self.key, True, True)
        with self.assertRaises(library.ScopeError):
            library.search("预算")
        (self.root / "archived.json").write_text("invalid")
        with self.assertRaises(library.ScopeError):
            library.uploads()
        with self.assertRaises(FileManagerError):
            catalog()
        with self.assertRaises(library.ScopeError):
            library.search("预算")
