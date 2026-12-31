# 双击快捷方式走 main → start → launch.main。先分清复用与新启动，再看 open_when_ready 怎样决定打开浏览器。
"""Windows 桌面入口。复用原生启动器，浏览器只在两个本机服务就绪后打开。"""
import ctypes
import msvcrt
import os
import shutil
import socket
import subprocess
import time

import httpx

import launch

URL = "http://127.0.0.1:8503"
API = "http://127.0.0.1:8765/api/health"


# 端口号 → 是否有进程接受 TCP 连接。connect_ex 返回 0 只证明连通，仍须核对服务返回的内容。
def listening(port):
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


# 复用传入的 HTTP 客户端检查 API 和 Streamlit，任一异常或未就绪就返回 False。这里没有发起模型推理。
def ready(client):
    try:
        api = client.get(API, headers={"X-KA-Client": "workspace"}).raise_for_status().json()
        if not isinstance(api, dict) or api.get("ok") is not True or "local" not in (api.get("models") or []):
            return False
        return client.get(URL + "/_stcore/health").raise_for_status().text.strip() == "ok"
    except (httpx.HTTPError, ValueError, TypeError):
        return False


# *children 收集可变数量的进程句柄，复用旧服务时可以为空。成功打开网页即返回，失败或超时抛异常。
def open_when_ready(*children, timeout=75):
    # 单调时钟适合算时间间隔，系统校时不会把等待期限向前或向后拨。
    deadline = time.monotonic() + timeout
    with httpx.Client(trust_env=False, timeout=1) as client:
        while time.monotonic() < deadline:
            if any(child.poll() is not None for child in children):
                raise RuntimeError("工作台启动失败，请查看知库终端。")
            if ready(client):
                os.startfile(URL)
                return
            time.sleep(0.4)
    raise RuntimeError("工作台未就绪，请检查 8503、8765 端口。如果正在用 Docker，请先停止容器工作台。")


# 接收 main 持有的锁文件，成功返回 0 或转交启动器退出码。抢锁失败时只等待，避免重复创建服务。
def start(lock):
    # Windows 在进程退出时自动释放字节锁。连续双击时，后来的进程只等待网页就绪。
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        open_when_ready()
        return 0
    # 任一端口已被占用就先尝试复用，健康检查失败也不会按端口强杀进程。
    if listening(8503) or listening(8765):
        open_when_ready(timeout=12)
        return 0

    # 与 run_app.ps1 -UseV2Qwen 使用同一个配置路径，快捷方式不包含任何密钥。
    config = launch.ROOT.parent / "knowledge_agent_v2" / ".env"
    if config.is_file():
        os.environ["KA_QWEN_CONFIG"] = str(config)
    ollama = None
    try:
        exe = shutil.which("ollama.exe")
        if exe and not listening(11434):
            env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434")
            ollama = subprocess.Popen([exe, "serve"], env=env)
        # 传递函数对象，类似把回调交给 C++ 调用方。写成 open_when_ready() 会在服务启动前就开始等待。
        return launch.main(on_started=open_when_ready)
    # 仅为本次创建的 Ollama 进程负责，保留用户此前运行的实例。
    finally:
        if ollama and ollama.poll() is None:
            ollama.terminate()
            ollama.wait()


# Windows 入口把可预期的启动异常转成提示框和退出码，双击启动时也能看到失败原因。
def main():
    ctypes.windll.kernel32.SetConsoleTitleW("知库 · Knowledge Agent V3 | Ctrl+C 停止")
    try:
        folder = launch.ROOT / ".runtime"
        folder.mkdir(exist_ok=True)
        # with 的资源生命周期可类比 RAII。此处明确调用上下文管理器的退出逻辑，不依赖 Python 何时回收对象。
        with (folder / "desktop.lock").open("a+b") as lock:
            return start(lock)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, SystemExit) as exc:
        ctypes.windll.user32.MessageBoxW(None, str(exc), "知库 · 启动提示", 0x10)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
