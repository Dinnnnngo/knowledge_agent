# 从 DOCUMENTS 的相似条款读到 CASES 的答案标注，最后看 demo_library 怎样通过 rag.library 在临时目录建库。
# eval_rag 和扩展评测复用这些样本。V3 的制度查询与审批也读取 DOCUMENTS，修改条款会同时改变演示业务依据。
"""固定的虚构材料与人工标注。每个文件只有一个片段，文件名就是稳定的证据 ID。"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.rag import library


# 公司名、金额条件或业务类别往往只差一个词。相似条款充当干扰项，检索到同主题并不等于命中正确来源。
DOCUMENTS = {
    "星湾采购审批.txt": "星湾采购制度：单笔金额满10000元的采购单须由财务主管审批。",
    "星湾采购小额.txt": "星湾采购制度：单笔金额低于10000元的采购单须由部门经理审批。",
    "云川采购审批.txt": "云川采购制度：单笔金额满10000元的采购单须由运营总监审批。",
    "星湾退货.txt": "星湾退货制度：退货单复核由仓储主管负责。",
    "云川退货.txt": "云川退货制度：退货单复核由售后主管负责。",
    "星湾仓库.txt": "星湾仓库制度：季度盘点表统一交给物资专员。",
    "云川仓库.txt": "云川仓库制度：季度盘点表统一交给库存经理。",
    "星湾培训.txt": "星湾培训制度：新员工培训签到表由培训专员保管。",
    "云川培训.txt": "云川培训制度：新员工培训签到表由人事主管保管。",
    "星湾售后.txt": "星湾售后制度：客户投诉登记在青松系统。",
    "云川售后.txt": "云川售后制度：客户投诉登记在海棠系统。",
    "星湾报销.txt": "星湾报销制度：单笔金额满10000元的差旅报销由总经理审批。",
}


# frozen=True 防止构造后直接改写字段。只传问题时来源与答案默认为 None，表示应拒答，不能计入命中率分母。
@dataclass(frozen=True)
class Case:
    question: str
    source: str | None = None
    expected: str | None = None


CASES = (
    Case("星湾单笔金额满10000元的采购单由谁审批？", "星湾采购审批.txt", "财务主管"),
    Case("星湾单笔金额低于10000元的采购单由谁审批？", "星湾采购小额.txt", "部门经理"),
    Case("云川退货单由谁复核？", "云川退货.txt", "售后主管"),
    Case("星湾季度盘点表交给谁？", "星湾仓库.txt", "物资专员"),
    Case("云川的新员工培训签到表归谁保管？", "云川培训.txt", "人事主管"),
    Case("星湾客户投诉登记在哪个系统？", "星湾售后.txt", "青松系统"),
    Case("星湾采购审批人的手机号码是多少？"),
    Case("云川季度盘点表须保存多少年？"),
)


# 评测脚本用 with demo_library() 包围检索，进入时建库，退出时恢复 ROOT；这里不返回向量库实例。
@contextmanager
def demo_library():
    # 独立命令进程内临时改根目录，异常退出也会还原。不要在并发网页请求中切换这个全局变量。
    with TemporaryDirectory(prefix="ka_v2_", ignore_cleanup_errors=True) as folder:
        with patch.object(library, "ROOT", Path(folder)):
            files = [library.save_upload(name, text.encode("utf-8")) for name, text in DOCUMENTS.items()]
            library.rebuild(files)
            # 每份样本恰好一块是用文件名代替片段编号评分的前提，块数异常就中止，避免沿用失效标注。
            if library.active()["chunks"] != len(DOCUMENTS):
                raise RuntimeError("样本切分已变化，请重新核对片段标注。")
            # 上层在 yield 暂停期间调用正常的 search；离开 with 后先撤销 patch，再退出临时目录上下文。
            yield
