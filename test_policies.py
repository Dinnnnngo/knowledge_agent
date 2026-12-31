# 制度原文检索的单元测试。先看 service.policies 的 catalog 与 search，再看 is_policy_query 如何为智能助手划分入口。
"""固定制度语料的检索与路由边界，无模型调用。"""
import unittest

from src.evaluation.dataset import CASES, DOCUMENTS
from src.service.policies import catalog, is_policy_query, search


class PoliciesTest(unittest.TestCase):
    # 核对目录和内置 DOCUMENTS 的来源、文本及分类，企业筛选与问题冲突时必须返回空列表。
    def test_catalog(self):
        entries = catalog()
        self.assertEqual(len(entries), 12)
        self.assertEqual({r["source"]: r["text"] for r in entries}, DOCUMENTS)
        self.assertEqual({r["category"] for r in entries}, {"采购", "退货", "仓库", "培训", "售后", "报销"})
        self.assertEqual(search("", "云川"), [r for r in entries if r["company"] == "云川"])
        self.assertEqual(search("星湾采购规定", "云川"), [])
        self.assertEqual(search("采购", "未知"), [])

    # 复用评测题逐题调用制度检索。有依据时要求来源唯一且包含预期文字，无依据时要求空结果。这里不评估模型生成。
    def test_original_cases(self):
        for case in CASES:
            with self.subTest(case=case):
                hits = search(case.question)
                if case.source:
                    self.assertEqual([r["source"] for r in hits], [case.source])
                    self.assertIn(case.expected, hits[0]["text"])
                else:
                    self.assertFalse(hits)

    # 同一金额有中文、全角和比较符等写法。分组验证边界两侧匹配的企业与条款，不能只测阿拉伯数字。
    def test_amount_boundary(self):
        for amount in ("满一万元", "不低于一万", "大于等于1万", "≥10000", ">=10,000元", "一万二千元", "１００００元", "1.2万"):
            with self.subTest(amount=amount):
                hits = search(f"采购金额{amount}，谁来审批？")
                self.assertEqual([r["source"] for r in hits], ["星湾采购审批.txt", "云川采购审批.txt"])
        for amount in ("低于一万元", "未满1万", "<10000", "9999.99元", "九千八百元"):
            with self.subTest(amount=amount):
                self.assertEqual([r["source"] for r in search("采购" + amount)], ["星湾采购小额.txt"])
        # “小于等于一万”同时覆盖未满和刚好一万两种情况，星湾对应两条制度，不能只按末尾的数字选一条。
        self.assertEqual(len(search("采购金额<=10000元", "星湾")), 2)
        self.assertEqual(len(search("采购金额小于等于一万元", "星湾")), 2)
        self.assertEqual(len(search("采购金额低于12000元", "星湾")), 2)
        self.assertEqual(search("低于一万差旅报销"), [])
        self.assertEqual(search("低于一万元采购审批", "云川"), [])
        self.assertEqual(search("采购金额满一万元谁审批", "星湾")[0]["category"], "采购")

    # 只验证独立制度问题的路由标记。带单号、文档指代或操作指令的输入即使含有审批关键词，也应留给其他路径判断。
    def test_routing(self):
        for q in ("采购金额满一万元，谁来审批？", "采购单满10000元谁审批？", "云川退货谁复核？",
                  "星湾培训制度", "季度盘点表交给谁？", "差旅报销规定", "投诉登记在哪里？"):
            self.assertTrue(is_policy_query(q), q)
        for q in ("你好", "这笔采购单谁审批？", "采购单 PO-1001 谁审批", "查采购单", "它的采购制度是什么",
                  "星湾采购审批.txt说了什么？", "上传的采购制度", "请总结采购制度", "文档中采购满一万元谁审批",
                  "请帮我审批采购单", "发起采购审批", "修改采购制度", "谁审批？", "青禾项目最终审批人是谁？",
                  "这一个采购单谁审批", "请帮我把采购单审批一下", "知识库中的采购审批规定", "星湾采购单状态"):
            self.assertFalse(is_policy_query(q), q)
