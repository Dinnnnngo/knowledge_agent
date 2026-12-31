# 采购只读接口。先读 client.query_order 的上下文分流，再跟 server.Session 到 orders.lookup。
# 业务聊天经 MCP 查单，手动快查可直接调用订单仓库。人工决定及订单写入另见 state.approval。
"""星湾采购示例。接口只开放查单，审批由另一个受控工作流处理。"""
