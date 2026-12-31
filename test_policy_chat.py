# 企业制度聊天的回归入口。沿 continues 的追问判断、resolve 的上下文合并，再对照 service.policies 检索结果。
"""制度会话的关键边界。只使用工程已内置的演示文本，无需模型或向量库。"""
import json
import unittest

from src.service.policy_chat import continues, resolve


# 从本轮命中行收集来源集合，便于比较制度覆盖范围。集合忽略顺序和重复，不能据此判断排序质量。
def sources(turn):
    return {r["source"] for r in turn["rows"]}


class PolicyChatTest(unittest.TestCase):
    # 从星湾满额审批开始，先换金额再换公司。缺少对应小额条款时要说明无法确定，同时保留下一问所需的企业信息。
    def test_company_and_amount_followup(self):
        a = resolve("星湾采购满一万元谁审批？", {})
        self.assertEqual(sources(a), {"星湾采购审批.txt"})
        # 先经 JSON 编解码得到独立快照，再核对 resolve 没有原地修改传入的历史字典。
        saved = json.loads(json.dumps(a["memory"]))
        self.assertTrue(continues("那八千呢？", saved))
        self.assertTrue(continues("那么如果只有八千元的话？", saved))
        self.assertTrue(continues("这两家公司有什么区别？", saved))
        b = resolve("那八千呢？", saved)
        self.assertEqual(sources(b), {"星湾采购小额.txt"})
        self.assertIn("采购单应由谁审批", b["query"])
        self.assertNotIn("一万", b["query"])
        self.assertEqual(saved, a["memory"])
        c = resolve("云川呢？", b["memory"])
        self.assertFalse(c["rows"])
        for key in ("云川", "八千", "无法确定"):
            self.assertIn(key, c["message"])
        d = resolve("如果改为12000元呢？", c["memory"])
        self.assertEqual(sources(d), {"云川采购审批.txt"})

    # 交叉测试单公司、两家公司对比和话题切换。进入培训后应清除采购金额，避免下一次短问沿用无关条件。
    def test_retrieval(self):
        self.assertEqual(sources(resolve("如果我在星湾采购12000元的电脑，找谁？", {})),
                         {"星湾采购审批.txt"})
        t = resolve("两家公司的采购制度有什么区别？", {})
        self.assertEqual(sources(t), {"星湾采购审批.txt", "星湾采购小额.txt", "云川采购审批.txt"})
        self.assertFalse(t["message"])
        small = resolve("星湾低于一万元采购谁审批？", {})
        self.assertEqual(sources(small), {"星湾采购小额.txt"})
        self.assertFalse(resolve("云川呢", small["memory"])["rows"])
        self.assertEqual(sources(resolve("那退货制度呢？", small["memory"])), {"星湾退货.txt"})
        changed = resolve("云川的培训制度是什么？", small["memory"])
        self.assertEqual(sources(changed), {"云川培训.txt"})
        self.assertEqual(changed["memory"]["amount"], "")
        self.assertFalse(continues("八千呢", changed["memory"]))
        self.assertEqual(sources(resolve("星湾呢", changed["memory"])), {"星湾培训.txt"})

    # 企业筛选限制可查范围。对订单、办事、文档等跨域输入还要同时核对追问判定和实际命中，避免借旧记忆误答。
    def test_isolation(self):
        mem = resolve("采购5000元谁审批", {}, "星湾")["memory"]
        for q in ("云川呢？", "两家有什么不同", "云川退货", "另一家呢？"):
            self.assertFalse(resolve(q, mem, "星湾")["rows"], q)
        self.assertFalse(resolve("那八千呢？", mem, "云川")["rows"])
        self.assertFalse(resolve("云川呢？", {})["rows"])
        self.assertFalse(resolve("采购审批人电话？", mem)["rows"])
        for q in ("查询 PO-1001", "帮我审批采购单", "上传的采购文件", "今天天气怎么样", "库存数量",
                  "发起采购审批申请", "审批这笔采购单", "星湾采购审批.txt说了什么？"):
            self.assertFalse(continues(q, mem), q)
            self.assertFalse(resolve(q, mem, "星湾")["rows"], q)
        # 完整的新问题也可能属于制度查询。这里仅验证不把它解释为上一轮的省略式追问。
        for q in ("星湾采购满一万元谁审批？", "月亮项目的负责人呢？", "它的状态呢？", "帮我总结文档", "你好"):
            self.assertFalse(continues(q, mem), q)
