# 采购数据访问层。由 MCP 服务、手动快查和审批初始化复用。先看 lookup 的两种库，再看 initialize 与 _bootstrap 的并发保护。
"""虚构订单仓库。MCP 与审批流程共享字段约定，查询只接受单号。"""
from contextlib import closing
from pathlib import Path
import re
import sqlite3


DEMO_ORDERS = {"PO-1001": (12800, "待审批"), "PO-1002": (3800, "已完成"), "PO-1003": (6200, "待审批")}


# 收到已打开的连接后初始化一次样本表。BEGIN IMMEDIATE 先争取写事务，拿到后复查，避免两次首访都插入样本。
def _bootstrap(db: sqlite3.Connection):
    # 并发首访只能有一个初始化者。只在首次建表插入示例，不会把已变动的订单还原。
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='purchase_orders'").fetchone():
            return
        db.execute("""CREATE TABLE purchase_orders (
            order_id TEXT PRIMARY KEY, amount_yuan INTEGER NOT NULL CHECK (amount_yuan >= 0),
            status TEXT NOT NULL)""")
        # executemany 反复执行参数化语句。星号把每个二元组解包成金额、状态，与单号拼成三个绑定值。
        db.executemany("INSERT INTO purchase_orders VALUES (?, ?, ?)",
                       [(key, *value) for key, value in DEMO_ORDERS.items()])


# 按服务路径准备库目录和样本表。closing 负责关闭连接，内部事务的提交或回滚由 _bootstrap 管理。
def initialize(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        # 已有库的常规读不需要等待写锁。
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='purchase_orders'").fetchone():
            _bootstrap(db)


# 把订单号规范化后查单。缺号、格式错和合法编号查无结果各有独立错误码，便于上层给出不同提示。
def lookup(path: Path | None, order_id: str) -> dict:
    """返回订单字段或业务错误。path 来自服务配置，None 仅用于兼容原独立演示入口。"""
    key = order_id.strip().upper() if isinstance(order_id, str) else ""
    if not key:
        return {"error": "missing_order_id", "message": "请提供采购单号。"}
    if not re.fullmatch(r"PO-[0-9]{4}", key):
        return {"error": "invalid_order_id", "message": "采购单号应为 PO- 加四位数字。"}
    if path is not None:
        # 首次使用文件库时初始化可能写入样本。后续实际查单另开只读连接，不能把整段初始化也理解为只读。
        initialize(path)
    # mode=ro 由 SQLite 强制只读。参数占位符将订单编号与 SQL 语句隔离。
    uri = ":memory:" if path is None else path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if path is None:
            _bootstrap(db)
        # 单个绑定参数也要放进序列，(key,) 中的逗号构造单元素元组，省掉会把字符串按字符拆开绑定。
        row = db.execute("SELECT amount_yuan, status FROM purchase_orders WHERE order_id=?", (key,)).fetchone()
    if row is None:
        return {"error": "not_found", "message": f"未找到采购单 {key}，请核实单号。"}
    return {"order_id": key, "amount_yuan": row[0], "status": row[1]}
