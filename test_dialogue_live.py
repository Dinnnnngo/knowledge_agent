# 先跟随 serve 创建隔离服务，再看同一会话交错使用多个模块的真实回答。和 test_dialogue.py 的替身测试配套阅读。
"""本机推理验收。临时库、虚构文档，不读取历史会话。"""
import base64
from tempfile import TemporaryDirectory

from test_v3_live import serve


# 运行本机对话验收，逐轮检查关键事实与引用来源，任意断言失败就中止。
def main():
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with serve(tmp) as c:
            # 输入模块、问题及附加选项，返回正文和已引用文件名列表。候选但未引用的文件不算依据。
            def ask(mode, q, **options):
                data = dict(thread_id="shared", mode=mode, question=q, **options)
                result = c.post("chat", json=data).raise_for_status().json()
                refs = [r["source"] for r in result["sources"] if r["cited"]]
                print(mode, q, result["answer"], refs, flush=True)
                return result["answer"], refs

            # 刻意共用一个会话号，穿插业务查询后再追问制度，以暴露主题串用。
            answer, refs = ask("policy", "星湾采购满一万元谁来审批？")
            assert "财务主管" in answer and refs == ["星湾采购审批.txt"]
            assert "12800" in ask("business", "查 PO-1001")[0]
            answer, refs = ask("policy", "那八千呢？")
            assert "部门经理" in answer and refs == ["星湾采购小额.txt"]
            assert "无法确定" in ask("policy", "云川呢？")[0]
            assert "部门经理" in ask("business", "如果降低到9000元呢？")[0]
            assert "财务主管" in ask("business", "按实际金额谁审批？")[0]
            for name, value in [("星桥.md", "星桥项目的培训预算为八万元。"), ("山河.txt", "山河项目的培训预算为五千元。")]:
                c.post("documents", json={"name": name, "content": base64.b64encode(value.encode()).decode()}).raise_for_status()
            c.post("knowledge/build", json={}).raise_for_status()
            answer, refs = ask("qa", "星桥项目的培训预算是多少？")
            assert "星桥.md" in refs and any(n in answer for n in ("八万","8万","80000","80,000"))
        with serve(tmp) as c:
            answer, refs = ask("qa", "那山河呢？")
            assert "山河.txt" in refs and any(n in answer for n in ("五千","5千","5000","5,000"))
            assert "PO-1001" in ask("business", "目前状态呢？")[0]


if __name__ == "__main__":
    main()
