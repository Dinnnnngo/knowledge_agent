# V3 原生和容器共用的进程入口。沿 main 读端口检查、API 就绪、workspace.py 启动、两端回收。
"""一个进程管理本机工作台和 API。退出时只关闭本次启动的子进程。"""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx

ROOT = Path(__file__).resolve().parent


# 解析命令行并返回进程退出码。* 后的 on_started 只能按名称传入，桌面入口用它接收两个子进程句柄。
def main(*, on_started=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-port", type=int, default=8765)
    parser.add_argument("--ui-port", type=int, default=8503)
    parser.add_argument("--container", action="store_true")
    args = parser.parse_args()
    # with 结束即释放探测用的 socket。此处能提前发现端口冲突，无法保证随后绑定一定成功。
    for port in (args.api_port, args.ui_port):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    # 沿用启动器的解释器和虚拟环境。Popen 立即交回进程对象，此时服务可能还没开始监听。
    python = [sys.executable, "-B", "-X", "utf8", "-m"]
    server = subprocess.Popen(python + ["src.service.server", "--port", str(args.api_port)], cwd=ROOT)
    ui = None
    try:
        # 健康检查直连本机。单次请求超时与外层尝试次数共同约束等待，启动中的暂时拒绝连接可重试。
        with httpx.Client(trust_env=False, timeout=2, headers={"X-KA-Client":"workspace"}) as client:
            for _ in range(120):
                if server.poll() is not None:
                    raise SystemExit("后端启动失败，请查看终端消息。")
                try:
                    res = client.get(f"http://127.0.0.1:{args.api_port}/api/health")
                    if res.is_success and res.json().get("ok"):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(.5)
            # 这个 else 属于 for，只有循环耗尽且从未 break 才执行。
            else:
                raise SystemExit("后端未就绪。")
        # ** 展开并复制当前环境。后端已启动，这两项密钥只从即将传给 UI 的副本移除。
        env = {**os.environ, "KA_PORT": str(args.api_port)}
        for name in ("ZHIPU_API_KEY", "DASHSCOPE_API_KEY"):
            env.pop(name, None)
        address = "0.0.0.0" if args.container else "127.0.0.1"
        ui = subprocess.Popen(python + ["streamlit", "run", "workspace.py", "--server.address", address,
                              "--server.port", str(args.ui_port), "--server.headless", "true",
                              "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env)
        # 创建 UI 进程后再通知桌面入口，由回调继续检查网页是否可访问。
        if on_started is not None:
            on_started(server, ui)
        print(f"Knowledge Agent V3  http://127.0.0.1:{args.ui_port}", flush=True)
        # poll() 的 None 表示还在运行，0 表示已经正常退出，不能用简单的真假判断替代。
        while server.poll() is None and ui.poll() is None:
            time.sleep(.5)
        return server.returncode or ui.returncode or 0
    except KeyboardInterrupt:
        return 0
    # 启动中途失败也会进入 finally，所以 ui 可以为 None。只处理手头的子进程，避免误关其他服务。
    finally:
        for proc in (ui, server):
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait()


if __name__ == "__main__":
    sys.exit(main())
