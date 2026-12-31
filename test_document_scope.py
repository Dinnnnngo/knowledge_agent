# unittest 验证限定文档的检索边界。先读假向量，再顺着 library.search 到工作流 QA 入参检查。
"""限定文档范围的检索回归。临时库使用本地假向量，生成环节只验证传入证据。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.embeddings import Embeddings

from src.rag import hybrid, library, vectorstore


class FakeEmbeddings(Embeddings):
    # 将一批文本映射到两个方向。故意让目标文档与查询方向垂直，模拟相关文档被干扰项挤出候选。
    def embed_documents(self, texts):
        return [[0.0, 1.0] if "目标" in text else [1.0, 0.0] for text in texts]

    # 所有问题返回固定查询向量，让候选顺序只受测试设计影响，不依赖真实模型。
    def embed_query(self, text):
        return [1.0, 0.0]


class DocumentScope(unittest.TestCase):
    # 对照全库与限定范围的结果，验证各模式都先限制候选再取前几项，而非先全库截断再过滤。
    def test_filter_before_top_k(self):
        self.enterContext(patch.dict("os.environ", ANONYMIZED_TELEMETRY="False"))
        # enterContext 把退出操作登记到当前测试的清理阶段，即便断言失败也会尝试恢复临时资源。
        temp = self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True))
        self.enterContext(patch.object(library, "ROOT", Path(temp)))
        self.enterContext(patch.object(vectorstore, "get_embeddings", return_value=FakeEmbeddings()))
        # 同名不同内容。两份目标在全库的相似度和词频排序中都落在前 12 之外。
        texts = ["预算 " * 6 + str(i) for i in range(14)] + ["目标甲预算为五万元。", "目标乙预算为两万元。"]
        files = [library.save_upload("计划.txt", s.encode()) for s in texts]
        a, b = [p.parent.name for p in files[-2:]]
        library.rebuild(files)
        before = library.active()

        # 输入检索模式，返回命中文档 ID 集合。只核对是否越界，不要求各模式具有相同的片段顺序。
        def found(mode):
            return {d.metadata["document_id"] for d in library.search("预算", mode=mode)}

        for mode in hybrid.MODES:
            # subTest 在失败信息中标出模式，便于确认哪条检索路径漏用了范围条件。
            with self.subTest(mode=mode):
                baseline = found(mode)
                self.assertTrue(baseline.isdisjoint({a, b}))
                with library.use_scope([a, b, a]):
                    self.assertEqual(found(mode), {a, b})
                    # 故意在内层范围抛错，退出后应恢复外层范围，不能把后续查询锁在单份文件中。
                    with self.assertRaisesRegex(RuntimeError, "模拟中断"), library.use_scope([b]):
                        self.assertEqual(found(mode), {b})
                        raise RuntimeError("模拟中断")
                    self.assertEqual(found(mode), {a, b})
                with library.use_scope([]):
                    self.assertEqual(found(mode), baseline)

        from src.graph import workflow
        with library.use_scope([a]), patch.object(workflow, "answer_question", return_value="模拟") as qa:
            workflow.build_workflow().invoke({"intent": "qa", "user_query": "预算"})
            # 通过 mock 的调用记录查看真正交给回答函数的第一项位置参数，固定回复本身不参与评分。
            self.assertEqual([d.page_content for d in qa.call_args.args[0]], [texts[-2]])
        self.assertEqual(library.active(), before)

    # 文件名冒充 ID、旧版清单或文件已移出当前索引都应报错，不能静默改成查全库。
    def test_invalid_or_stale_scope(self):
        with self.assertRaises(library.ScopeError), library.use_scope(["计划.txt"]):
            self.fail("非法 ID 不得生效")
        key = "a" * 64
        for manifest in ({"files": [key]}, {"files": [], "lexical_schema": 1}):
            with patch.object(library, "active", return_value=manifest), library.use_scope([key]):
                with self.assertRaises(library.ScopeError):
                    library.search("预算")
