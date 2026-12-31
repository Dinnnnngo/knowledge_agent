# 办事大厅通过服务接口调用本模块。先沿 start → _run → _review 看暂停，再沿 decide 看恢复、写回订单和审计。
# 最后看 reset_demo 如何开始下一轮。业务事务由 Store 管理，LangGraph 检查点独立保存，二者不能共用提交假设。
"""LangGraph 管理人工暂停点。申请、模拟订单和审计记录在同一业务事务内提交。"""
from contextlib import contextmanager
from pathlib import Path
import re
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.procurement.orders import DEMO_ORDERS, initialize
from src.state.store import Store, check_thread, enable_replays, now

# 只对缺少指定扩展的情形提供内存降级。若是扩展内部别的依赖缺失，继续抛出以便定位安装问题。
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ModuleNotFoundError as exc:
    if exc.name != "langgraph.checkpoint.sqlite":
        raise
    SqliteSaver = None


# TypedDict 描述字典的预期键，total=False 允许状态只有部分字段。类型标注不会在运行时替代后面的决定校验。
class ApprovalState(TypedDict, total=False):
    draft: dict
    decision: str


# 节点以草稿为中断载荷，恢复时 interrupt 返回人工决定。返回的字典只更新 decision，图会保留已有的 draft。
def _review(state: ApprovalState):
    # resume 会从这个节点的开头重新执行。中断之前不能发送通知或执行订单写入。
    approve = interrupt(state["draft"])
    if type(approve) is not bool:
        raise ValueError("审批决定必须为布尔值。")
    return {"decision": "approved" if approve else "rejected"}


# 按业务库路径提供一次图调用所用的检查点保存器。with 包住编译和执行，退出后释放持久化连接。
@contextmanager
def _checkpoints(path: Path):
    if SqliteSaver is None:
        # 仅用于没有 SQLite 扩展的旧环境。进程重启后从业务表恢复草稿，再次进入等待节点。
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
    else:
        # 与业务库分开文件，避免业务事务和 LangGraph 的后台保存线程争用写锁。
        target = Path(path).with_name(Path(path).name + ".checkpoints.sqlite")
        with SqliteSaver.from_conn_string(str(target)) as saver:
            yield saver


# 把申请草稿送入单节点图。approve 为 None 时仅建立或确认等待点，函数返回 None。传布尔值则恢复并返回审批状态。
def _run(path: Path, draft: dict, approve: bool | None = None):
    graph = StateGraph(ApprovalState)
    graph.add_node("review", _review)
    graph.add_edge(START, "review")
    graph.add_edge("review", END)
    # 一笔申请一个执行线程，同一个聊天会话下的多笔申请不共享中断。
    # 这里的 thread_id 是 LangGraph 的恢复键，取申请编号。草稿里的同名字段则是聊天会话编号，二者不可互换。
    config = {"configurable": {"thread_id": draft["request_id"]}}
    with _checkpoints(path) as saver:
        app = graph.compile(checkpointer=saver)
        # snapshot.next 描述还有哪些节点等待执行。没有待执行节点也可能是上次图已完成但业务事务未提交。
        snapshot = app.get_state(config)
        # 业务表仍为 pending 时，检查点文件丢失或上一轮在事务提交前崩溃均可重新设立暂停点。
        if not snapshot.next:
            paused = app.invoke({"draft": draft}, config)
            if not paused.get("__interrupt__"):
                raise RuntimeError("未进入人工审批等待状态。")
        elif snapshot.values.get("draft") != draft:
            raise ValueError("审批草稿与检查点不一致，请核对。")
        # 显式判断 None 很关键。False 是有效的驳回决定，用普通真值判断会让驳回一直停在等待状态。
        if approve is not None:
            result = app.invoke(Command(resume=approve), config)
            return result["decision"]


# 将输入单号规范为大写后做整串匹配，返回数据库查询键，非法值在访问订单前被拒绝。
def _key(order_id):
    key = order_id.strip().upper() if isinstance(order_id, str) else ""
    if not re.fullmatch(r"PO-[0-9]{4}", key):
        raise ValueError("请提供有效的采购单号，例如 PO-1001。")
    return key


# 校验提交者填写的可显示姓名，返回去掉首尾空白的审计字段。
def _actor(actor):
    # 本机演示记录手填姓名，不代表已完成身份验证或岗位授权。
    if not isinstance(actor, str) or not 1 <= len(actor.strip()) <= 40 or not actor.isprintable():
        raise ValueError("请输入操作人姓名，限 1 至 40 个可显示字符。")
    return actor.strip()


# 从申请和本次操作参数提取审计字段，复用调用方连接写入前后状态。这里不提前提交，失败时业务修改一起回滚。
def _record(db, draft, thread_id, actor, action, before, after, stamp):
    db.execute("""INSERT INTO approval_audit
                  (request_id, order_id, thread_id, actor, action, before_status, after_status, created_at)
                  VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
               (draft["request_id"], draft["order_id"], thread_id, actor, action, before, after, stamp))


# 按单号找最新且未被重置的申请，找不到返回 None。NOT EXISTS 按申请编号关联审计表，不会把旧轮决定当新申请。
def _current(db, key):
    # 一次明确的重置结束一个演示周期。已结束的申请仍参与历史与审计查询。
    return db.execute("""SELECT r.* FROM approval_requests r WHERE r.order_id=?
                         AND NOT EXISTS (SELECT 1 FROM approval_audit a
                           WHERE a.request_id=r.request_id AND a.action='reset')
                         ORDER BY r.created_at DESC LIMIT 1""", (key,)).fetchone()


# 将查询行复制为返回字典。已处理记录从审计表查操作人，缺历史日志时保留未知标记。
def _with_actor(db, row):
    result = dict(row)
    if row["status"] != "pending":
        entry = db.execute("SELECT actor FROM approval_audit WHERE request_id=? AND action=?",
                           (row["request_id"], row["status"])).fetchone()
        result["actor"] = entry["actor"] if entry else "历史未记录"
    return result


# 用订单金额选择规则，返回审批人、来源和证据。满一万元含等号，草稿保存当时的条款，后续展示可以核对。
def policy_for(amount: int) -> dict:
    """查询页与审批草稿共用同一条星湾规则。预览规则不创建申请。"""
    from src.evaluation.dataset import DOCUMENTS
    source, approver = (("星湾采购审批.txt", "财务主管") if amount >= 10000
                        else ("星湾采购小额.txt", "部门经理"))
    return dict(approver=approver, source=source, evidence=DOCUMENTS[source])


# 以会话与单号发起申请，返回新草稿或本会话已有申请。等待人工决定时已退出本次函数，不会一直占用事务。
def start(path: Path, thread_id: str, order_id: str) -> dict:
    check_thread(thread_id)
    key = _key(order_id)
    initialize(path)
    with Store(path).connection() as db:
        # 先拿写锁再检查唯一性。双击提交可找回同一申请，其他会话无法获得该申请内容。
        # BEGIN IMMEDIATE 在读取前就申请写事务。第二个写入者须等待或超时，不能同时按“尚无申请”继续写入。
        db.execute("BEGIN IMMEDIATE")
        existing = _current(db, key)
        if existing:
            if existing["thread_id"] != thread_id:
                raise ValueError("此订单已存在审批申请。")
            return _with_actor(db, existing)
        order = db.execute("SELECT * FROM purchase_orders WHERE order_id=?", (key,)).fetchone()
        if not order:
            raise ValueError(f"未找到采购单 {key}，请核实单号。")
        if order["status"] != "待审批":
            raise ValueError("仅待审批采购单可发起申请。")
        amount = order["amount_yuan"]
        # 双星号把规则字典展开为具名字段。插入时 SQL 占位符按这些键取值，字段改名需要同步核对。
        draft = dict(request_id=uuid4().hex, thread_id=thread_id, order_id=key,
                     amount_yuan=amount, **policy_for(amount),
                     status="pending", created_at=now(), decided_at=None)
        _run(path, draft)
        db.execute("""INSERT INTO approval_requests
                      (request_id, thread_id, order_id, amount_yuan, approver, source,
                       evidence, status, created_at, decided_at)
                      VALUES (:request_id, :thread_id, :order_id, :amount_yuan, :approver,
                              :source, :evidence, :status, :created_at, :decided_at)""", draft)
        _record(db, draft, thread_id, "演示申请人", "submitted", "待审批", "待审批", draft["created_at"])
    return draft


# 按会话与申请号定位待处理记录，接收明确的人工决定，返回含操作人和时间的结果。并发提交只有仍处于 pending 的请求可继续。
def decide(path: Path, thread_id: str, request_id: str, approve: bool, actor: str = "演示审批人") -> dict:
    check_thread(thread_id)
    actor = _actor(actor)
    if type(approve) is not bool or not isinstance(request_id, str):
        raise ValueError("请提供申请编号和明确的审批决定。")
    with Store(path).connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM approval_requests WHERE thread_id=? AND request_id=?",
                         (thread_id, request_id)).fetchone()
        if not row:
            raise ValueError("本会话找不到该申请。")
        if row["status"] != "pending":
            raise ValueError("此申请已处理，不能重复审批。")
        # 核对源订单。使用同一事务，杜绝核对与决定之间的订单变更。
        order = db.execute("SELECT status, amount_yuan FROM purchase_orders WHERE order_id=?",
                           (row["order_id"],)).fetchone()
        if not order or order["status"] != "待审批" or order["amount_yuan"] != row["amount_yuan"]:
            raise ValueError("订单已变更，请重新核对，未提交决定。")
        # 图给出英文状态，订单保存中文状态。申请、订单、审计由同一业务连接提交，任一步异常都不能只留下部分业务写入。
        status = _run(path, dict(row), approve)
        timestamp = now()
        db.execute("UPDATE approval_requests SET status=?,decided_at=? WHERE request_id=?",
                   (status, timestamp, request_id))
        after = "已通过" if status == "approved" else "已驳回"
        db.execute("UPDATE purchase_orders SET status=? WHERE order_id=?", (after, row["order_id"]))
        _record(db, row, thread_id, actor, status, order["status"], after, timestamp)
    return dict(row, status=status, decided_at=timestamp, actor=actor)


# 按会话列出申请，逐条补上历史操作人并按新到旧返回。这里保留已重置的轮次，和 _current 的使用目的不同。
def list_requests(path: Path, thread_id: str) -> list[dict]:
    check_thread(thread_id)
    with Store(path).connection() as db:
        return [_with_actor(db, row) for row in db.execute(
            "SELECT * FROM approval_requests WHERE thread_id=? ORDER BY created_at DESC", (thread_id,))]




# 界面预览时按单号取当前已处理申请的编号。没有候选时字典里的值为 None，预览本身不更改订单。
def reset_candidate(path, order_id):
    """返回当前可重置的申请编号，兼容没有审计日志的旧记录。"""
    with Store(path).connection() as db:
        row = _current(db, _key(order_id))
        return {"request_id": row["request_id"] if row and row["status"] != "pending" else None}


# 按确认操作恢复指定演示单的初始状态并返回订单摘要。thread_id 记入操作日志，候选按订单选取，不限制在原申请会话。
def reset_demo(path: Path, thread_id: str, order_id: str, confirm: bool, actor: str = "演示审批人",
               *, expected_request=None) -> dict:
    """只开放可审批样本。重置保留旧决定和检查点，下轮使用全新 request_id。"""
    check_thread(thread_id)
    actor = _actor(actor)
    key = _key(order_id)
    if confirm is not True:
        raise ValueError("请确认重置演示订单。")
    if key not in DEMO_ORDERS or DEMO_ORDERS[key][1] != "待审批":
        raise ValueError("仅支持重置 PO-1001 和 PO-1003。")
    amount, initial = DEMO_ORDERS[key]
    with Store(path).connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = _current(db, key)
        if not row:
            raise ValueError("该订单尚无已处理申请或已重置。")
        if row["status"] == "pending":
            raise ValueError("请先处理待审批申请，不能直接重置。")
        # 调用方传入预览编号时，在写锁内再比对一次，防止旧页面重置另一轮决定。省略该参数就没有这一层校验。
        if expected_request is not None and row["request_id"] != expected_request:
            raise ValueError("该订单已有新一轮审批，请刷新后重新核对。")
        order = db.execute("SELECT * FROM purchase_orders WHERE order_id=?", (key,)).fetchone()
        # 旧版本只更新申请，原单仍可能处于待审批。禁止覆盖被外部改动的金额或状态。
        expected = "已通过" if row["status"] == "approved" else "已驳回"
        if (not order or order["amount_yuan"] != amount or row["amount_yuan"] != amount
                or order["status"] not in (initial, expected)):
            raise ValueError("订单已变更，无法安全重置。")
        enable_replays(db)
        db.execute("UPDATE purchase_orders SET status=? WHERE order_id=?", (initial, key))
        # 审计中的 reset 是 _current 排除旧申请的依据。只恢复订单状态会导致下一次 start 仍命中旧申请。
        _record(db, row, thread_id, actor, "reset", order["status"], initial, now())
    return dict(order_id=key, amount_yuan=amount, status=initial)


# 按单号跨轮返回审计字典列表，按记录编号倒序供界面回看。这里没有按聊天会话过滤。
def audit(path: Path, order_id: str) -> list[dict]:
    """本机单用户按单查看真实记录。旧库中缺失的操作人和日志均不补造。"""
    key = _key(order_id)
    with Store(path).connection() as db:
        return [dict(row) for row in db.execute(
            "SELECT * FROM approval_audit WHERE order_id=? ORDER BY id DESC", (key,))]
