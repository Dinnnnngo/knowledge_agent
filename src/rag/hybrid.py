# library.rebuild 调 build 持久化关键词权重；library._retrieve 查 lexical，再按模式选用 fuse 和 rerank。
"""V3 文档检索。阅读顺序为分词、建倒排表、召回、融合、重排。无额外模型依赖。"""
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
INDEX = "lexical.sqlite3"
# 中文连续段取双字，字母数字编号作为完整词保留，避免把 FX-7500-X1 和 FX-7500-X2 当成同一个型号。
_PART = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u3400-\u9fff]+")


# 生成器依次返回词项，建库和提问共用同一规则。全角和大小写归一后，中文“采购单”产出“采购”和“购单”。
def tokens(text: str):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    for part in _PART.findall(normalized):
        if part.isascii() or len(part) == 1:
            yield part
        else:
            for i in range(len(part) - 1):
                yield part[i:i + 2]


# 输入新版本目录和有序片段，写入 SQLite 词表及原文。函数结束后由上层统一发布版本。
def build(folder: Path, chunks: list[Document]):
    """同一活动版本内用 chunk_no 联结 Chroma 和倒排表，禁止复用旧倒排表。"""
    counts = [Counter(tokens(doc.page_content)) for doc in chunks]
    # 第一层 Counter 记录片段内词频，迭代它只遍历键，因此 df 统计含有该词的片段数，重复出现也只计一次。
    df = Counter(term for row in counts for term in row)
    n = len(chunks)
    avg = sum(row.total() for row in counts) / n or 1
    # 词频饱和与长度归一化。索引版本写入后保持只读，因此整项 BM25 权重可提前计算。
    # 闭包读取外层统计量，逐条产生 (词, 片段号, 权重) 供 executemany 消费，不再构造完整的倒排记录列表。
    def postings():
        k1, b = 1.5, 0.75
        for i, row in enumerate(counts):
            penalty = k1 * (1 - b + b * row.total() / avg)
            for term, tf in row.items():
                # 罕见词的 df 小，idf 较大。分母也含词频 tf，重复同一个词的收益会逐渐减小。
                idf = math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
                yield term, i, idf * tf * (k1 + 1) / (tf + penalty)

    # 两个上下文按逆序退出。内层 db 提交或回滚打开的事务，外层 closing 再关闭连接，二者职责不同。
    with closing(sqlite3.connect(folder / INDEX)) as db, db:
        db.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, content TEXT, metadata TEXT)")
        db.execute("CREATE TABLE postings(term TEXT, id INTEGER, weight REAL, PRIMARY KEY(term,id)) WITHOUT ROWID")
        db.executemany("INSERT INTO chunks VALUES(?,?,?)", (
            (i, doc.page_content, json.dumps(doc.metadata, ensure_ascii=False))
            for i, doc in enumerate(chunks)
        ))
        db.executemany("INSERT INTO postings VALUES(?,?,?)", postings())


# 以问题、候选上限和可选文档 ID 查询倒排表，按命中词权重之和返回原文对象，同分按片段号排序。
def lexical(folder: Path, question: str, limit: int, ids: tuple[str, ...] = ()) -> list[Document]:
    # 同一个词重复提问也只计一次；完全没有可用词时直接返回空候选。
    terms = sorted(set(tokens(question)))
    if not terms:
        return []
    # SQL 的动态部分只有占位符，用户输入必须作为参数传递。mode=ro 避免路径错误时静默建新库。
    placeholders = ",".join("?" for _ in terms)
    # 复用现有元数据。作用域在 LIMIT 前生效，词频权重仍使用建库时的全局统计。
    scope = ""
    params = [*terms]
    if ids:
        scope = """AND id IN (
            SELECT id FROM chunks
            WHERE json_extract(metadata, '$.document_id') IN (SELECT value FROM json_each(?))
        )"""
        # ID 序列作为一个 JSON 参数交给 json_each 展开；词项则逐个占位，末尾再绑定条数上限。
        params.append(json.dumps(ids))
    sql = f"""
        SELECT content, metadata FROM chunks JOIN (
            SELECT id, SUM(weight) AS score FROM postings WHERE term IN ({placeholders})
            {scope}
            GROUP BY id ORDER BY score DESC, id LIMIT ?
        ) AS hits USING(id) ORDER BY score DESC, id
    """
    try:
        with closing(sqlite3.connect((folder / INDEX).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return [Document(page_content=text, metadata=json.loads(meta))
                    for text, meta in db.execute(sql, (*params, limit))]
    except (sqlite3.Error, ValueError, TypeError) as exc:
        raise ValueError("关键词索引不可用，请重建知识库。") from exc


# 单星号收集任意多路有序列表，按版本内片段号合并，返回按融合分降序排列的 (Document, 分数) 列表。
def fuse(*rankings):
    """RRF 仅相加排名倒数，避免直接比较向量距离和 BM25 两种量纲。"""
    scores = Counter()
    docs = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            key = doc.metadata["chunk_no"]
            docs[key] = doc
            # 同一片段若分别排第 1 和第 3，就累加 1/61 与 1/63；只出现一次的片段也能留下。
            scores[key] += 1 / (60 + rank)
    return [(docs[key], score) for key, score in scores.most_common()]


# 只在已有候选内调整顺序，无法召回两路都漏掉的片段。输出仍携带原来的 RRF 分数。
def rerank(question: str, candidates):
    """轻量规则重排。只提升明确词面证据，保留未命中精确词的语义候选。"""
    words = set(tokens(question))
    # 此处编号的定义较宽，含数字的 ASCII 词也包括纯数字，金额等问题同样可能触发重排。
    codes = {w for w in words if w.isascii() and any(ch.isdigit() for ch in w)}

    # 缺少编号时，词面覆盖率会重复放大 BM25，损害口语改写题。保留融合顺序。
    if not codes:
        return candidates

    # sorted 的 key 回调每次收到一个候选元组。交集大小分别衡量全部词和含数字词的覆盖率。
    def score(item):
        doc, rrf = item
        found = set(tokens(doc.page_content))
        coverage = len(words & found) / max(1, len(words))
        exact = len(codes & found) / len(codes)
        # 两路第一名累计为 2/61。归一化后再加词覆盖、精确编号/数值命中的启发式权重。
        return rrf * 61 / 2 + 0.35 * coverage + 0.75 * exact

    return sorted(candidates, key=score, reverse=True)
