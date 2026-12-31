# 端到端入口。先读 serve 的服务生命周期，再按 main 中的建库、流式查询、重启与审批核对实际返回。
"""只用临时目录和虚构材料，在真实回环 HTTP 上验证 Agent、MCP、检索和重启。"""
import base64
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx


# 把临时数据目录交给独立服务。装饰器使生成器可用于 with，yield 交出 HTTP 客户端，退出时回收进程。
@contextmanager
def serve(folder):
    with socket.socket() as sock:
        # 端口 0 让系统挑一个空闲端口，离开 with 后再由服务绑定。
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-m", "src.service.server",
                             "--port", str(port), "--data", folder])
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/", trust_env=False,
                          headers={"X-KA-Client":"workspace"}, timeout=240) as client:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("server stopped")
                try:
                    if client.get("health").raise_for_status().json()["ok"]:
                        break
                except httpx.HTTPError:
                    time.sleep(.5)
            else:
                raise TimeoutError
            yield client
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


# 命令行选择真实推理路径，云端需显式确认。断言逐项验收业务字段，不能用禁用 assert 的 -O 运行。
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-qwen4", action="store_true", help="同意发送虚构数据到百炼，可能消耗额度")
    cloud = parser.parse_args().confirm_qwen4
    selection = {"provider":"qwen4","consent":True} if cloud else {}
    thread = {"thread_id": "demo1"}
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with serve(tmp) as c:
            # 闭包复用当前客户端，**data 收集命名参数组装 JSON。非成功响应先抛错，再谈字段断言。
            def post(url, **data):
                return c.post(url, json=data).raise_for_status().json()

            for name, text in [("星桥.md", "星桥项目的培训预算为八万元。"), ("山河.txt", "山河项目的培训预算为五千元。")]:
                post("documents", name=name, content=base64.b64encode(text.encode()).decode())
            info = post("knowledge/build")
            assert info["chunks"] == 2 and info["lexical_schema"] == 1
            qa = post("chat", **thread, **selection, mode="qa", question="星桥项目的培训预算是多少？")
            print(qa["answer"], flush=True)
            assert any(x in qa["answer"] for x in ("八万","80000","8万","80,000"))
            # 答案包含目标金额还不够，至少一个被引用片段必须来自正确的文件。
            assert any(x["cited"] and x["source"]=="星桥.md" for x in qa["sources"])
            assert c.get("documents").json()["index"]["version"] == info["version"]
            frames = []
            # 增量读 SSE，event 行标识类型，data 行携带内容。首帧后穿插健康检查，观察服务能否响应另一请求。
            with c.stream("POST","chat/stream",json=dict(thread,**selection,question="请查询 PO-1001 的金额和状态。")) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line.startswith("event: "):
                        frames.append(line[7:])
                        print(frames[-1],flush=True)
                        if frames[-1] == "start":
                            assert c.get("health",timeout=5).json()["ok"]
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
            assert frames[0]=="start" and frames[-1]=="result" and "tool" in frames
            print(data["answer"], flush=True)
            assert data["order_id"]=="PO-1001" and "12800" in data["answer"].replace(",","")
            draft=post("approvals/start",**thread,order_id="PO-1001")
            assert draft["status"]=="pending"
        # 换进程但使用同一临时目录。能找回单号并继续审批，才说明这些状态没有只留在内存。
        with serve(tmp) as c:
            history=c.post("history",json=thread).json()
            assert len(history)==2 and history[-1]["order_id"]=="PO-1001"
            follow=c.post("chat",json=dict(thread,**selection,question="这笔订单应该由谁审批？请注明制度文件名。")).json()
            print(follow["answer"],flush=True)
            assert "财务主管" in follow["answer"] and "星湾采购审批.txt" in follow["answer"]
            action=dict(thread,request_id=draft["request_id"],approve=True)
            assert c.post("approvals/decide",json=action).json()["status"]=="approved"
            assert c.post("approvals/decide",json=action).status_code==400
            stats=c.get("metrics").json()["stats"]
            print("跨进程会话、审批、重复保护及统计",stats,flush=True)
            assert stats["count"]==3 and stats["final"]==3


if __name__ == "__main__":
    main()
