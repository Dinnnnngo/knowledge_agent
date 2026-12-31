# 独立对照实验。先读 TEXTS 与 CASES 的对应关系，再看 evaluate 如何轮换 hybrid.MODES 并汇总 library.search 返回的排名。
# 建库和向量查询仍依赖嵌入服务；要检查最终回答和引用，另看 eval_rag.py。
"""固定困难检索集。只测证据排序，不调用聊天模型，不读用户上传或已建库。"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from src.rag import hybrid, library
from src.utils.config import OLLAMA_EMBED_MODEL


# 同型号异后缀、新旧制度、同名项目与同义改写混排。每题只标一个直接证据来源。
TEXTS = [
    "北港冷却机 FX-7500-X1 的整机保修期为十二个月。",
    "北港冷却机 FX-7500-X2 的整机保修期为十八个月。",
    "北港冷却机 FX-7500-X3 的整机保修期为二十四个月。",
    "北港冷却机 FX-7500-X2 的维护保养周期为两个月。",
    "南港冷却机 FX-7500-X2 的整机保修期为九个月。",
    "星湾系统错误码 ERR-017 代表存储空间不足。请及时清理缓存。",
    "星湾系统错误码 ERR-071 代表网络超时。请联系网络管理员。",
    "星湾系统错误码 ERR-170 代表凭证已过期。请重新登录。",
    "云川系统错误码 ERR-071 代表凭证已过期。请重新登录。",
    "仓储合同 HT-2026-019 的货品验收责任人为赵宁。",
    "仓储合同 HT-2026-091 的货品验收责任人为刘明。",
    "仓储合同 HT-2026-190 的货品验收责任人为张悦。",
    "仓储合同 HT-2026-091 的付款审批人为周洁。",
    "青禾采购制度 2025 版规定，单笔满一万元交部门经理审批。",
    "青禾采购制度 2026 版规定，单笔满一万元交财务主管审批。",
    "青禾采购制度 2026 版规定，单笔低于一万元交项目组长审批。",
    "白鹭采购制度 2026 版规定，单笔满一万元交采购主管审批。",
    "青禾差旅制度 2026 版规定，单笔满一万元交总经理审批。",
    "白鹭新员工须在入职首日向人事专员提交身份证明和银行卡复印件。",
    "白鹭离职员工需向信息中心归还办公电脑，并注销账号。",
    "青禾新员工须在入职首周向行政部领取门禁卡。",
    "青禾差旅报销需向财务部提交交通票据及出差申请单。",
    "白鹭差旅报销需向行政部提交票据扫描件。",
    "白鹭员工忘记密码时须通过自助服务门户重置登录口令。",
]
# 人工标注用一基编号，对应下方创建的文件名。
CASES = [
    ("型号", "北港 fx-7500-x2 能免费修多久？", 2),
    ("型号", "FX-7500-X3 北港的整机保修期是多少？", 3),
    ("型号", "南港冷却机 FX-7500-X2 保修多久？", 5),
    ("型号", "FX-7500-X2 在北港多久保养一次？", 4),
    ("编号", "星湾出现 ERR-071 该找谁？", 7),
    ("编号", "云川 ERR-071 怎么处理？", 9),
    ("编号", "星湾报错 ERR-017 原因是什么？", 6),
    ("编号", "仓储 HT-2026-091 谁来验收？", 11),
    ("编号", "谁为 HT-2026-019 负责货品验收？", 10),
    ("编号", "HT-2026-091 付款时谁审批？", 13),
    ("制度", "2025 年青禾采购满一万元由谁审批？", 14),
    ("制度", "青禾采购 2026 版单笔满一万元由谁审批？", 15),
    ("制度", "青禾采购 2026 版低于一万元由谁审批？", 16),
    ("制度", "白鹭采购 2026 版单笔满一万元交给谁？", 17),
    ("改写", "白鹭新人报到需要带哪些材料？", 19),
    ("改写", "白鹭员工辞职后电脑要还给哪个部门？", 20),
    ("改写", "青禾新人从哪里拿到进楼的卡？", 21),
    ("改写", "白鹭账户密码记不住了该怎么办？", 24),
]


# 另设压力集，加入重复字母数字和口语改写。是否改善排序应查对应运行报告，不能从样本设计直接推断。
EXTRA_TEXTS = [
    "控制器固件版本 V3.114.0719-AAB 的恢复窗口为十分钟。",
    "控制器固件版本 V3.114.0719-ABA 的恢复窗口为二十分钟。",
    "控制器固件版本 V3.114.0719-BAA 的恢复窗口为三十分钟。",
    "控制器固件版本 V3.114.0719-BBA 的恢复窗口为四十分钟。",
    "控制器固件版本 V3.114.0719-BAB 的恢复窗口为五十分钟。",
    "控制器固件版本 V3.114.0719-ABB 的恢复窗口为六十分钟。",
    "星桥行政中心负责受理职工餐厅饭卡遗失补办申请。",
    "星桥财务中心负责核算职工餐厅原材料采购成本。",
    "星桥人事中心负责与新员工签订劳动合同。",
    "星桥员工餐厅支持扫码支付，刷卡优惠政策维持不变。",
    "星桥新员工必须在入职当天到物业值班室登记门禁权限。",
    "星桥保卫处负责核查访客姓名及被访部门。",
    "星桥网络维护组负责办公区无线网络故障排除。",
    "星桥办公区打印机故障由行政前台安排维修。",
    "星桥工作人员遗忘账户密码可自助申请临时登录凭证。",
]
EXTRA_CASES = [
    ("版本", "V3.114.0719-AAB 支持多长的恢复窗口？", 25),
    ("版本", "V3.114.0719-ABA 版本可恢复多久？", 26),
    ("版本", "控制器 V3.114.0719-BAA 的恢复窗口是多少？", 27),
    ("版本", "固件 V3.114.0719-BBA 最多能等几分钟？", 28),
    ("版本", "V3.114.0719-BAB 允许的恢复时间是多少？", 29),
    ("版本", "V3.114.0719-ABB 恢复窗口有多久？", 30),
    ("口语", "星桥吃饭用的卡丢了怎么办？", 31),
    ("口语", "谁来算星桥食堂买菜花的钱？", 32),
    ("口语", "星桥新人要找谁签用工协议？", 33),
    ("口语", "星桥用手机付款能不能在食堂吃饭？", 34),
    ("口语", "星桥刚入职刷卡进楼要办什么手续？", 35),
    ("口语", "星桥有外来人员找同事，该谁检查？", 36),
    ("口语", "星桥办公室连不上 Wi-Fi 找谁？", 37),
    ("口语", "星桥打印不了文件该找谁修？", 38),
    ("口语", "星桥忘了密码怎样进系统？", 39),
]


# 按 stress 选择实验，返回语料、逐题排名及四种策略的统计。每个策略共享同一份建好的索引。
def evaluate(stress=False):
    # 压力模式扩充的是语料，计分只用 EXTRA_CASES。其标注编号紧接原语料，不能单独从 1 重新编号。
    texts = TEXTS + EXTRA_TEXTS if stress else TEXTS
    cases = EXTRA_CASES if stress else CASES
    rows = []
    # 临时替换模块变量 ROOT 使保存、建库、查询都指向实验目录。这是进程内全局修改，不能与在线查询混用。
    with TemporaryDirectory(prefix="ka_hybrid_", ignore_cleanup_errors=True) as tmp, patch.object(library, "ROOT", Path(tmp)):
        files = [library.save_upload(f"doc{i:02}.txt", text.encode()) for i, text in enumerate(texts, 1)]
        library.rebuild(files)
        assert library.active()["chunks"] == len(files)
        for i, (category, query, answer) in enumerate(cases):
            # 人工编号从 1 起，先映射回生成的文件名，再查它在本次候选中的排名，不用 chunk_no 当排名。
            expected = files[answer - 1].name
            # 轮换执行顺序，每次都调用真实检索入口；没有复用其他策略的候选集或计时。
            offset = i % len(hybrid.MODES)
            # 两个切片拼出轮换后的策略序列，分摊首次运行的额外开销；计时区间只包含本次检索。
            for mode in hybrid.MODES[offset:] + hybrid.MODES[:offset]:
                start = perf_counter()
                docs = library.search(query, mode=mode)
                elapsed = (perf_counter() - start) * 1000
                sources = [d.metadata["source"] for d in docs]
                rank = sources.index(expected) + 1 if expected in sources else None
                rows.append(dict(category=category, question=query, expected=expected, mode=mode,
                                 top4=sources, rank=rank, elapsed_ms=round(elapsed, 3)))
    stats = {}
    for mode in hybrid.MODES:
        samples = [r for r in rows if r["mode"] == mode]
        ranks = [r["rank"] for r in samples]
        # hit1、hit4 是题数。MRR@4 是截断排名倒数的平均值，第 2 名贡献 0.5，未进入前四贡献 0。
        stats[mode] = dict(count=len(samples), hit1=ranks.count(1), hit4=sum(bool(i) for i in ranks),
                           mrr4=round(mean(1/i if i else 0 for i in ranks), 4),
                           mean_ms=round(mean(r["elapsed_ms"] for r in samples), 3))
    return dict(created=datetime.now().astimezone().isoformat(), embedding=OLLAMA_EMBED_MODEL,
                corpus=texts, stress=stress, stats=stats, results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/hybrid.json"))
    parser.add_argument("--stress", action="store_true", help="附加压力集，建议使用 --output reports/hybrid_stress.json")
    args = parser.parse_args()
    path = args.output
    if path.exists():
        parser.error("请用 --output 选择新的报告文件，避免覆盖。")
    report = evaluate(args.stress)
    path.parent.mkdir(exist_ok=True, parents=True)
    # x 要求文件此前不存在，即使路径检查后有其他进程抢先创建，也会拒绝覆盖。
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(report["stats"])
