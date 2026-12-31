# ChatService 保存对话后调用 record，执行概览通过 API 读取 dashboard。先看写入字段，再看统计口径。
"""独立的执行统计，只记录耗时、工具名和计数。问题和答案仅保存在会话表。"""
import json
import math
import sqlite3
from contextlib import closing


# 将本轮工具摘要和模型用量写到指定 SQLite 库，不返回统计值。数据库错误由调用方处理。
def record(path, turn):
    # 两个上下文逆序退出。内层 db 负责提交或回滚，外层 closing 才会关闭连接，类似分层 RAII。
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS agent_runs(
            trace_id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            thread_id TEXT, model TEXT, reason TEXT, elapsed REAL,
            tokens INTEGER, calls INTEGER, retries INTEGER, tools TEXT)""")
        use = turn["usage"]
        # 问号是 SQL 参数占位符。工具列表另编码成 JSON 文本，读取时再还原结构。
        db.execute("""INSERT INTO agent_runs(trace_id,thread_id,model,reason,elapsed,tokens,calls,retries,tools)
                      VALUES(?,?,?,?,?,?,?,?,?)""",
                   (turn["trace_id"], turn["thread_id"], turn["model"], turn["reason"],
                    turn["elapsed"], use["input_tokens"] + use["output_tokens"], use["calls"],
                    use["retries"], json.dumps(turn["tools"], ensure_ascii=False)))


# 按数据库路径返回最近最多 100 轮的明细和汇总。尚未产生统计表时返回空面板。
def dashboard(path):
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='agent_runs'").fetchone():
            return {"runs": [], "stats": {}}
        # Row 支持按列名取值，把查询结果转成字典后就不再依赖打开的连接。
        db.row_factory = sqlite3.Row
        runs = [dict(row) for row in db.execute("SELECT * FROM agent_runs ORDER BY rowid DESC LIMIT 100")]
    for row in runs:
        row["tools"] = json.loads(row["tools"])
    times = sorted(r["elapsed"] for r in runs)
    # 最近秩法。正常结束只说明程序走完，不替代正确性评测。
    # 闭包读取已排序的耗时列表。排名从 1 起算，列表下标从 0 起算，空样本返回 None。
    def percentile(q):
        return times[math.ceil(q * len(times)) - 1] if times else None
    # 对布尔表达式求和时 True 计作 1，得到正常结束的轮数。
    return {"runs": runs, "stats": {
        "count": len(runs), "final": sum(r["reason"] == "final" for r in runs),
        "p50": percentile(.5), "p95": percentile(.95), "tokens": sum(r["tokens"] for r in runs),
    }}
