# unittest 在 Windows 上检查 desktop 的启动判定与打开行为，先看健康探测，再对比就绪和超时分支。
"""桌面入口测试。用模拟 HTTP 响应验证端口冲突时不会打开其他服务。"""
import os
import unittest
from unittest.mock import patch

import httpx

# 条件导入避免在其他系统加载 Windows 专用入口，下方类装饰器另外标明整组用例应跳过。
if os.name == "nt":
    import desktop


@unittest.skipUnless(os.name == "nt", "仅 Windows 桌面入口")
class DesktopTests(unittest.TestCase):
    # 枚举接口响应、页面健康文本及期望值，验证两端都符合特征时才判定可以访问。
    def test_health_requires_both_services(self):
        api = {"ok": True, "models": ["local"]}
        for reply, page, expected in [(api, "ok", True), (api, "starting", False),
                                      ({"ok": True}, "ok", False), (None, "ok", False)]:
            # MockTransport 把每次请求交给这个回调。按网址核对请求，再用本轮循环变量构造响应。
            def handle(request):
                if str(request.url) == desktop.API:
                    self.assertEqual(request.headers["X-KA-Client"], "workspace")
                    return httpx.Response(200, json=reply)
                self.assertEqual(str(request.url), desktop.URL + "/_stcore/health")
                return httpx.Response(200, text=page)
            # 仅替换 HTTP 传输层，ready 的请求组装与结果判断仍执行真实代码。
            with httpx.Client(transport=httpx.MockTransport(handle)) as client:
                self.assertEqual(desktop.ready(client), expected)

    # 模拟首次未就绪、重试后可用。替换等待与系统打开动作，并检查仅打开一次预期地址。
    def test_reopen(self):
        with patch.object(desktop, "ready", side_effect=[False, True]), \
             patch.object(desktop.time, "sleep"), patch.object(os, "startfile") as opened:
            desktop.open_when_ready()
            opened.assert_called_once_with(desktop.URL)

    # 用零等待预算触发失败，既要得到 RuntimeError，也要验证没有误打开网页。
    def test_unavailable(self):
        with patch.object(os, "startfile") as opened:
            with self.assertRaises(RuntimeError):
                desktop.open_when_ready(timeout=0)
            opened.assert_not_called()
