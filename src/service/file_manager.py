# FastAPI 的文档管理后端。建议从 catalog 和 set_archived 读起，再沿 preview 比较活动索引与原件两条路径。
"""工作台文档管理。请求只接受上传 ID，不允许用路径读取本机其他文件。"""
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from src.ingest.loader import load_document
from src.rag import hybrid, library
from src.rag.splitter import split_documents

PAGE_SIZE = 5
TEXT_BLOCK = 1200


# 文件管理边界用专门的异常类型传递可读提示，便于接口层区别处理预期失败与未知故障。
class FileManagerError(ValueError):
    """可直接展示给用户的固定消息，不能包含本机路径或底层异常。"""


# 检查当前清单与配套文件，返回三元组。未建库与清单异常都没有可读索引，区别在第三项。
def _index():
    """返回活动版本目录、入库 ID 和异常标记。损坏的清单不影响查看上传原件。"""
    try:
        info = library.active()
        if info == {}:
            return None, set(), False
        version = info["version"]
        files = info["files"]
        if not re.fullmatch("[a-f0-9]{32}", version) or not isinstance(files, list):
            raise ValueError
        folder = library.ROOT / version
        # resolve 之后再核对父目录，避免仅凭版本名拼接信任路径。混合检索还要求词法索引存在。
        if folder.resolve().parent != library.ROOT.resolve() or not (folder / "chroma.sqlite3").is_file():
            raise ValueError
        if info.get("lexical_schema") != 1 or not (folder / hybrid.INDEX).is_file():
            raise ValueError
        return folder, set(files), False
    except (KeyError, TypeError, ValueError, OSError):
        return None, set(), True


# 给管理页生成按时间倒排的文件列表。下划线接收本次用不到的目录，只取成员集合与异常标记。
def catalog() -> list[dict]:
    _, indexed, invalid = _index()
    rows = []
    try:
        removed = library.archived_ids()
        for path in library.uploads(include_archived=True):
            key = path.parent.name
            stat = path.stat()
            # 可见性与是否曾经入库是两件事。归档后快照可能仍含此 ID，但界面应优先显示已移除。
            archived = key in removed
            if archived:
                status = "已移除"
            elif invalid:
                status = "索引异常或版本过旧"
            else:
                status = "已索引" if key in indexed else "未索引"
            # 原上传接口校验后将临时文件移至最终位置。旧数据仅能以文件时间估算。
            timestamp = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds")
            rows.append(dict(id=key, name=path.name, size_bytes=stat.st_size, uploaded_at=timestamp,
                             status=status, archived=archived, indexed=key in indexed and not archived))
    except (ValueError, OSError) as exc:
        # from exc 保留底层异常链方便排查，向调用者提供固定提示，避免暴露磁盘路径。
        raise FileManagerError("读取文档目录失败，请检查上传目录和移除清单。") from exc
    return sorted(rows, key=lambda r: r["uploaded_at"], reverse=True)


# 处理已确认的移除或恢复，返回 ID 与新标记。只更新可见性清单，恢复操作不会自动建库。
def set_archived(document_id: str, archived: bool, confirm: bool) -> dict:
    # 这里严格要求布尔值，防止把非空字符串或整数 1 当成用户明确确认。
    if type(archived) is not bool or confirm is not True:
        raise FileManagerError("请先明确确认本次文档操作。")
    try:
        library.mark_archived(document_id, archived)
    except (ValueError, OSError) as exc:
        raise FileManagerError("文档不可用或移除清单无法更新，请刷新后检查。") from exc
    return {"id": document_id, "archived": archived}


# 按活动版本目录、文件 ID 和跳过的记录数查询，返回当前页片段与该文件的片段总数。
def _indexed_chunks(folder, key, offset):
    # 读取同版本 BM25 片段表。这里分页的是某一文件的片段，原始 PDF 页码另行保留。
    # SQLite URI 指定只读，缺库时报错，避免预览时创建空库。uri=True 才会按 URI 解释连接参数。
    uri = (folder / hybrid.INDEX).resolve().as_uri() + "?mode=ro"
    condition = " FROM chunks WHERE json_extract(metadata, '$.document_id') = ?"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        # (key,) 的逗号构成单元素元组。值经参数绑定传入，COUNT 和分页查询共用同一筛选条件。
        total = db.execute("SELECT COUNT(*)" + condition, (key,)).fetchone()[0]
        rows = db.execute("SELECT content, json_extract(metadata, '$.page')" + condition +
                          " ORDER BY id LIMIT ? OFFSET ?", (key, PAGE_SIZE, offset))
        # 枚举从 offset + 1 开始，跨页保持连续编号。连接关闭前把游标数据读入列表。
        items = [dict(number=i, text=text, page=pdf_page)
                 for i, (text, pdf_page) in enumerate(rows, offset + 1)]
    if not total or any(len(item["text"]) > TEXT_BLOCK for item in items):
        raise FileManagerError("索引片段不完整或格式异常，请重建索引。")
    return items, total


# 按原件路径、预览类型和偏移返回展示块与总数。临时切分只为预览，不写回向量库。
def _source_blocks(path, kind, offset):
    docs = load_document(str(path))
    if kind == "chunks":
        docs = split_documents(docs)
    items = []
    total = 0
    for doc in docs:
        text = doc.page_content
        pdf_page = doc.metadata.get("page")
        # 长正文再按展示长度分块。遍历全量才能得到页数，只收集当前窗口，PDF 原始页码从零起算。
        for start in range(0, len(text), TEXT_BLOCK):
            total += 1
            if offset < total <= offset + PAGE_SIZE:
                items.append(dict(number=total, text=text[start:start + TEXT_BLOCK],
                                  page=pdf_page + 1 if type(pdf_page) is int else None))
    return items, total


# 对外接收 ID、预览类型与从 1 起算的页号，返回含来源说明的分页数据，非法请求统一报错。
def preview(document_id: str, kind: str = "text", page: int = 1) -> dict:
    if kind not in ("text", "chunks") or type(page) is not int or not 1 <= page <= 10_000_000:
        raise FileManagerError("请选择有效的预览类型和页码。")
    offset = (page - 1) * PAGE_SIZE
    try:
        path = next((p for p in library.uploads() if p.parent.name == document_id), None)
        if not path:
            raise FileManagerError("文档不存在或已移除，请刷新或先恢复。")
        folder, indexed, _ = _index()
        # 只有已入库且查看切片才读取索引。其他情况重新解析原件，不能把临时结果标成真实索引。
        if kind == "chunks" and document_id in indexed:
            items, total = _indexed_chunks(folder, document_id, offset)
            origin = "活动索引中的实际片段"
        else:
            items, total = _source_blocks(path, kind, offset)
            origin = "上传文件解析正文" if kind == "text" else "按当前切分规则预览，非索引记录"
        if not items:
            raise FileManagerError("预览页码超出范围，请返回第一页。")
        # 解析期间其他请求可能移除文件，返回前再核对一次可见性。这只是复查，不提供跨请求锁。
        if document_id in library.archived_ids():
            raise FileManagerError("文档已移除，请先恢复。")
    except FileManagerError:
        raise
    except (ValueError, RuntimeError, OSError, TypeError, sqlite3.Error) as exc:
        raise FileManagerError("无法读取预览，请检查原文或索引状态。") from exc
    # 分子加 PAGE_SIZE - 1 再整除即向上取整，最后不足一页也需要一个页码。
    return dict(id=document_id, name=path.name, page=page, pages=(total + PAGE_SIZE - 1) // PAGE_SIZE,
                total=total, kind=kind, origin=origin, items=items)
