# V3 的 ChatService、会话接口与审批工作流共用这个 SQLite 访问层。先读 connection，再对照 append、history 与审批表约束。
# 此库保存可展示的业务记录。LangGraph 的恢复位置由 approval._checkpoints 单独管理。
"""会话与人工审批共用业务库。每次操作单独打开连接，不在多个线程之间共享游标。"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


# 保留原草稿的十个字段，使旧 LangGraph 检查点可以继续恢复。
REQUEST_SCHEMA = """
    CREATE TABLE IF NOT EXISTS approval_requests (
        request_id TEXT PRIMARY KEY NOT NULL,
        thread_id TEXT NOT NULL,
        order_id TEXT NOT NULL,
        amount_yuan INTEGER NOT NULL,
        approver TEXT NOT NULL,
        source TEXT NOT NULL,
        evidence TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('pending', 'approved', 'rejected')),
        created_at TEXT NOT NULL,
        decided_at TEXT
    )"""
# 部分唯一索引只约束待处理记录。一个订单可以留下多轮历史，数据库仍会拒绝第二笔同时待批的申请。
PENDING_INDEX = """CREATE UNIQUE INDEX IF NOT EXISTS one_pending_order
                   ON approval_requests(order_id) WHERE status = 'pending'"""


# 检查当前连接中的申请表索引，返回是否仍有旧版单号唯一约束。此判断依赖本项目的旧表结构。
def _legacy_requests(db):
    # 本项目旧表只有一个列级 UNIQUE，主键对应的索引 origin 是 pk。
    return any(row["origin"] == "u" for row in db.execute("PRAGMA index_list(approval_requests)"))


# 仅重置流程需要迁移。沿用传入的事务，避免迁移成功而重置失败。按列位置复制要求新旧表列序一致。
def enable_replays(db):
    """旧库将单号设为永久唯一。用户首次确认重置时，在同一写事务内保留原表并复制申请。"""
    if not _legacy_requests(db):
        return
    db.execute("ALTER TABLE approval_requests RENAME TO approval_requests_before_replay")
    db.execute(REQUEST_SCHEMA)
    db.execute("INSERT INTO approval_requests SELECT * FROM approval_requests_before_replay")
    db.execute(PENDING_INDEX)


# 返回带时区的 UTC 字符串。统一时区和精度使会话目录使用同一格式比较最近活动时间。
def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


# 写入和读取前校验会话编号。合法时直接返回，异常由调用层处理，格式通过不代表已经验证用户身份。
def check_thread(thread_id: str):
    if not isinstance(thread_id, str) or not thread_id.strip() or len(thread_id) > 128:
        raise ValueError("请提供有效的会话编号。")


# Store 持有数据库路径，具体操作按需开连接。共享一个仓库对象不等于让多个工作线程共享一个游标。
class Store:
    # 以业务库路径建立目录与缺失表，已有表保留。聊天按会话编号和递增 id 建索引，审批事件另以申请和动作限制重复。
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute(REQUEST_SCHEMA)
            if not _legacy_requests(db):
                db.execute(PENDING_INDEX)
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chat_thread ON chat_turns(thread_id, id);
                CREATE TABLE IF NOT EXISTS approval_audit (
                    id INTEGER PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('submitted','approved','rejected','reset')),
                    before_status TEXT NOT NULL,
                    after_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(request_id, action)
                );
                CREATE INDEX IF NOT EXISTS approval_order_log ON approval_audit(order_id, id);
            """)

    # 调用方用 with 取得一条临时连接。yield 期间执行调用方的 SQL，异常会沿上下文返回事务管理器触发回滚。
    @contextmanager
    def connection(self):
        # timeout 是等待数据库锁的时限。Row 工厂允许 row["status"] 按列名取值，离开连接后可转换为普通字典。
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            # with db 在正常退出时提交，异常时回滚。连接本身仍须显式关闭。
            with db:
                yield db
        finally:
            db.close()

    # 将一个会话下的本轮字典编码为 JSON 写入。allow_nan=False 拒绝非标准数值，避免以后 SQLite 解析失败。
    def append(self, thread_id: str, turn: dict):
        check_thread(thread_id)
        if not isinstance(turn, dict):
            raise ValueError("对话轮次必须为字典。")
        # 保存业务返回值的快照，不持有调用方可继续修改的对象。调用方不能传密钥或客户端。
        payload = json.dumps(turn, ensure_ascii=False, allow_nan=False)
        with self.connection() as db:
            db.execute("INSERT INTO chat_turns(thread_id,created_at,payload) VALUES(?,?,?)",
                       (thread_id, now(), payload))

    # 按会话和可选模块读取最近记录，返回按对话先后排列的字典列表。传 None 会跨模块，独立记忆依赖上层传入 mode。
    def history(self, thread_id: str, mode: str | None = None) -> list[dict]:
        check_thread(thread_id)
        with self.connection() as db:
            # 先筛选模块再限制条数，避免其他模块占满窗口。LIMIT 只影响这次读取，不会删除早期记录。
            rows = db.execute("""SELECT payload FROM chat_turns WHERE thread_id=?
                                AND (? IS NULL OR json_extract(payload,'$.mode')=?)
                                ORDER BY id DESC LIMIT 8""", (thread_id, mode, mode)).fetchall()
        # 先取最新八条，再倒回对话顺序。调用方可用最后一条已核实的订单号处理追问。
        return [json.loads(row["payload"]) for row in reversed(rows)]

    # 为指定模块生成会话目录。scoped 是本条 SQL 内的临时结果，标题取本模块首问，排序取该会话最近时间。
    def mode_sessions(self, mode: str) -> list[dict]:
        """只展示当前聊天区的标题。旧会话即使包含混合记录也不会串题。"""
        with self.connection() as db:
            return [dict(row) for row in db.execute("""
                WITH scoped AS (
                    SELECT id,thread_id,created_at,json_extract(payload,'$.question') AS question
                    FROM chat_turns WHERE json_extract(payload,'$.mode')=?
                )
                SELECT s.thread_id, MAX(created_at) AS updated_at, COUNT(*) AS turn_count,
                    (SELECT substr(question,1,40) FROM scoped WHERE thread_id=s.thread_id
                     ORDER BY id LIMIT 1) AS title
                FROM scoped s GROUP BY s.thread_id ORDER BY updated_at DESC
            """, (mode,))]

    # 总目录合并聊天与申请事件，返回每个会话的标题、时间和对话数。UNION ALL 保留所有事件，标记列只给聊天计数。
    def sessions(self) -> list[dict]:
        # 仅做本机演示的会话目录，thread_id 不是用户身份凭据。
        with self.connection() as db:
            return [dict(row) for row in db.execute("""
                WITH events AS (
                    SELECT thread_id, created_at AS ts, 1 AS is_chat FROM chat_turns
                    UNION ALL
                    SELECT thread_id, COALESCE(decided_at,created_at), 0 FROM approval_requests
                )
                SELECT e.thread_id, MAX(ts) AS updated_at, SUM(is_chat) AS turn_count,
                    COALESCE(
                        (SELECT substr(json_extract(payload,'$.question'),1,40)
                         FROM chat_turns WHERE thread_id=e.thread_id ORDER BY id LIMIT 1),
                        (SELECT order_id FROM approval_requests
                         WHERE thread_id=e.thread_id ORDER BY created_at LIMIT 1), '会话'
                    ) AS title
                FROM events e GROUP BY e.thread_id ORDER BY updated_at DESC
            """)]
