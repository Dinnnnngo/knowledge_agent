# 直接运行 main，test_v3_live.serve 会启动本地服务子进程。先跟文档与真实本地模型，再看重启后的审批恢复。
"""本地收尾验收，使用独立服务、虚构材料和临时索引，绝不重置已有工作台数据。"""
import base64
from tempfile import TemporaryDirectory

from test_v3_live import serve


# 在同一临时目录分两次启服，检查模型引用、文档可见性、跨进程状态与审计结果。断言失败即中断。
def main():
    texts = ["青禾试点的培训预算为80000元。交付日为周五。由林安负责培训。",
             "青禾试点的培训预算为50000元。交付日为周四。由林安负责培训。"]
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with serve(tmp) as client:
            # 闭包按调用时的 client 发送 JSON，HTTP 失败先抛错，成功才返回对象。下次启服会绑定新的 client。
            def post(route, **kw):
                return client.post(route, json=kw, timeout=600).raise_for_status().json()
            ids = [post("documents", name=f"方案{n}.md", content=base64.b64encode(t.encode()).decode())["id"]
                   for n, t in enumerate(texts)]
            # 相同项目给出两份冲突预算，联合总结与对比都要明确保留两种数值和对应出处。
            for mode in ("joint", "compare"):
                result = post("chat", mode=mode, thread_id="multi", question="培训预算与交付日",
                              document_ids=ids)
                answer = result["answer"]
                print(mode, result["reason"], answer, flush=True)
                assert result["reason"] == "final" and all(n in answer for n in ("80000", "50000", "[片段"))
                refs = [r for r in result["sources"] if r["cited"]]
                assert len({r["source"] for r in refs}) == 2
                # 外层 all 要求每个引用都有原文支持，内层 any 允许出自任一材料。这里没有逐一验证文件归属。
                assert all(any(r["text"] in t for t in texts) for r in refs)
            # 建库后仅移除第一份文件。问答的候选和答案共同证明过滤是否生效，恢复还需核对索引版本未变。
            version = post("knowledge/build")["version"]
            post("documents/archive", document_id=ids[0], archived=True, confirm=True)
            qa = post("chat", mode="qa", thread_id="q", question="青禾试点的培训预算是多少？")
            print("移除后", qa["answer"], [r["source"] for r in qa["sources"]], flush=True)
            assert "50000" in qa["answer"].replace(",", "") or "五万" in qa["answer"]
            assert qa["sources"] and all(r["source"] == "方案1.md" for r in qa["sources"])
            post("documents/archive", document_id=ids[0], archived=False, confirm=True)
            assert client.get("documents").json()["index"]["version"] == version
            assert len(client.get("documents").json()["files"]) == 2
            draft = post("approvals/start", thread_id="review", order_id="PO-1001")
        # 第二次用同一临时目录重启服务，复用申请号验证等待中的流程能否脱离旧进程继续审批。
        with serve(tmp) as client:
            post("approvals/decide", thread_id="review", request_id=draft["request_id"], approve=True, actor="林安")
            # 分别在通过与重置后核对快查和业务对话，避免两个入口读取到不同的订单状态。
            for status in ("已通过", "待审批"):
                row = post("orders/lookup", order_id="PO-1001")
                chat = post("chat", mode="business", thread_id="order", question="PO-1001状态")
                print("表单与 MCP", row["status"], chat["answer"], flush=True)
                assert status == row["status"] and status in chat["answer"]
                if status == "已通过":
                    post("approvals/reset", thread_id="review", order_id="PO-1001", confirm=True,
                         actor="林安", request_id=draft["request_id"])
            # 审计按新到旧展示。重置只改变当前状态，之前的提交和通过记录仍应可查。
            audit = post("approvals/audit", order_id="PO-1001")
            assert [a["action"] for a in audit] == ["reset", "approved", "submitted"]
            assert audit[1]["actor"] == "林安"
            print("跨重启审批与重置记录通过", flush=True)


if __name__ == "__main__":
    main()
