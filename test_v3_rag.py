# 按分词 → 两路名次融合 → 重排 → 活动版本切换阅读。向量命中来自测试替身，不能用这些结果推断真实召回率。
"""V3 检索回归。禁用真实模型，所有上传、版本文件均写到独立临时目录。"""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from src.rag import library, hybrid


class HybridTests(unittest.TestCase):
    # 用临时根目录和两个补丁隔离建库与查库，保留真实的关键词索引和发布流程。
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "ROOT", self.folder))
        self.store = self.enterContext(patch.object(library, "load_vectorstore")).return_value
        self.enterContext(patch.object(library, "build_vectorstore", side_effect=self.write_fake))

    # 模拟建库函数的参数约定。只建立存在性检查所需的文件，并让检索替身原样交回传入片段。
    def write_fake(self, chunks, root, reset):
        folder = Path(root)
        folder.mkdir()
        (folder / "chroma.sqlite3").touch()
        self.store.similarity_search.return_value = chunks

    # 验证中文相邻双字切分和全角编号归一化，防止长单号命中短前缀。
    def test_terms(self):
        self.assertEqual(list(hybrid.tokens("采购单 ＦＸ-７５００-X2")), ["采购", "购单", "fx-7500-x2"])
        self.assertNotIn("po-1001", set(hybrid.tokens("PO-10010")))

    # 将两条排序相反的候选表融合，再检查精确型号能否打破平局及普通问句能否保持原序。
    def test_merge_and_rerank(self):
        a, b = [Document(page_content=f"设备 FX-72-X{i}", metadata={"chunk_no":i}) for i in (1, 2)]
        ranked = hybrid.fuse([a, b], [b, a])
        self.assertEqual(len(ranked), 2)
        # 同一片段在两路分列第一、第二，RRF 累加名次倒数。这里的分数没有概率含义。
        self.assertAlmostEqual(ranked[0][1], 1 / 61 + 1 / 62)
        self.assertEqual(hybrid.rerank("FX-72-X2", ranked)[0][0], b)
        self.assertEqual(hybrid.rerank("FX-72-X1", ranked)[0][0], a)
        synonym = Document(page_content="办公区网络故障由维护组处理。")
        distractor = Document(page_content="办公室打印机故障由前台处理。")
        baseline = [(synonym, 0.031), (distractor, 0.030)]
        self.assertEqual(hybrid.rerank("办公室连不上 Wi-Fi 找谁？", baseline), baseline)

    # 重复传同一文件只应建一个片段。模拟 PDF 页下标 3，检查各检索模式都保留展示页码 4 和来源。
    def test_pdf_metadata_and_dedup(self):
        path = library.save_upload("设备.txt", b"placeholder")
        doc = Document(page_content="交付项目 FX-72-X2", metadata={"page":3})
        with patch.object(library, "load_document", return_value=[doc]):
            library.rebuild(iter([path, path]))
        self.assertEqual(library.active()["chunks"], 1)
        self.assertEqual(library.active()["files"], [path.parent.name])
        for mode in hybrid.MODES:
            result, = library.search("FX-72-X2", mode=mode)
            self.assertEqual(result.metadata["source"], path.name)
            self.assertEqual(result.metadata["page"], 4)
            self.assertEqual(result.metadata["document_id"], path.parent.name)

    # 让关键词索引构建中途失败，确认读者仍看到旧版本。成功切换后再检查旧文件保留情况。
    def test_bm25_and_publication(self):
        a = library.save_upload("a.txt", "型号 A-101".encode())
        b = library.save_upload("b.txt", "型号 B-202".encode())
        library.rebuild([a])
        before = library.active()
        with patch.object(hybrid, "build", side_effect=OSError), self.assertRaises(OSError):
            library.rebuild([b])
        self.assertEqual(library.active(), before)
        # 把加载向量库变成一调用就失败的陷阱，证明关键词查询可独立执行。
        with patch.object(library, "load_vectorstore", side_effect=AssertionError):
            self.assertEqual(library.search("A-101", mode="bm25")[0].metadata["source"], "a.txt")
            self.assertFalse(library.search("B-202", mode="bm25"))
        library.rebuild([b])
        self.assertNotEqual(library.active()["version"], before["version"])
        self.assertFalse(library.search("A-101", mode="bm25"))
        self.assertTrue((self.folder / before["version"] / hybrid.INDEX).is_file())

    # 模拟只有向量库的历史版本，默认搜索可兼容，显式要求 BM25 则应提示缺失。
    def test_legacy(self):
        folder = self.folder / "demo"
        folder.mkdir()
        (folder / "chroma.sqlite3").touch()
        (self.folder / "active.json").write_text(json.dumps({"version":"demo"}))
        library.search("测试")
        self.store.similarity_search.assert_called_once_with("测试", k=4)
        with self.assertRaisesRegex(ValueError, "旧索引"):
            library.search("测试", mode="bm25")
        self.assertFalse((folder / hybrid.INDEX).exists())

    # 缺少关键词文件时查询不应偷偷建库。非法模式名同样应被拒绝。
    def test_missing_lexical(self):
        with self.assertRaisesRegex(ValueError, "关键词索引"):
            hybrid.lexical(self.folder, "PO-1001", 4)
        self.assertFalse((self.folder / hybrid.INDEX).exists())
        with self.assertRaises(ValueError):
            library.search("测试", mode="invalid")


if __name__ == "__main__":
    unittest.main()
