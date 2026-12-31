# V3 文档库入口。先从 service/api.py 追到 save_upload → uploads → rebuild，再从 workflow.run_qa 追到 search。
# 源文件由内容摘要标识，每次建库另取版本号。active.json 记录当前可查询版本，二者生命周期不同。
import hashlib
import json
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from src.ingest.loader import load_document
from src.rag import hybrid
from src.rag.splitter import split_documents
from src.rag.vectorstore import build_vectorstore, load_vectorstore

from src.utils.config import OLLAMA_EMBED_MODEL

# 同一把进程内锁保护上传、移除清单更新和最终发布，耗时的解析建库不全程持锁。
_upload_lock = threading.Lock()
# ContextVar 将范围绑定到当前执行上下文。并发请求可以选不同文件，不能改成全局共享的可变列表。
_scope: ContextVar[tuple[str, ...]] = ContextVar("document_scope", default=())
# parents[2] 从本文件回到项目根目录。测试可以把模块变量 ROOT 指向临时位置，隔离演示数据。
ROOT = Path(__file__).resolve().parents[2] / "data/chroma_db_app"


# 通过异常类型让上层区分范围已失效和正常查无匹配，避免把错误解释为文档没有依据。
class ScopeError(ValueError):
    """所选范围不能安全应用时拒绝检索，不能回退到全库。"""


# 上传按内容去重，因此换文件名也可能遇到归档记录，调用方应引导用户先恢复。
class ArchivedError(ValueError):
    """同一内容已被移除，要求用户显式恢复。"""


# 读取被移除的内容 ID，返回不可变集合。首次没有清单表示未移除，清单损坏却不能按空集处理。
def archived_ids() -> frozenset[str]:
    # 逻辑移除仅改变一份名单，不动上传原件、活动清单和历史索引。
    try:
        keys = json.loads((ROOT / "archived.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return frozenset()
    except (OSError, ValueError) as exc:
        raise ScopeError("无法读取文档移除清单，已暂停检索。") from exc
    if not isinstance(keys, list) or any(
        not isinstance(k, str) or not re.fullmatch("[0-9a-f]{64}", k) for k in keys
    ):
        raise ScopeError("文档移除清单已损坏，已暂停检索。")
    return frozenset(keys)


# file_manager 传入内容 ID 和目标移除状态，重复设为同一状态直接返回；只更新可见性，不负责重建。
def mark_archived(key: str, archived: bool):
    # 同一进程内串行修改，先写临时清单再替换。旧查询看到的始终是完整快照。
    with _upload_lock:
        if not any(p.parent.name == key for p in uploads(include_archived=True)):
            raise ValueError("找不到文档。")
        keys = set(archived_ids())
        if archived == (key in keys):
            return
        if archived:
            keys.add(key)
        else:
            keys.discard(key)
        temporary = ROOT / (uuid4().hex + ".json")
        temporary.write_text(json.dumps(sorted(keys)), encoding="utf-8")
        temporary.replace(ROOT / "archived.json")


# ChatService 用 with 绑定本次允许检索的 ID。装饰器把含 yield 的生成器包装为上下文管理器。
@contextmanager
def use_scope(ids: list[str]):
    # 同名文件也可能内容不同，只使用完整的上传 ID。空列表显式表示全库。
    if not isinstance(ids, list) or any(
        not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key) for key in ids
    ):
        raise ScopeError("文档范围无效，请重新选择文件。")
    # dict.fromkeys 保序去重，tuple 固定本次选择。set 返回的 token 记录旧绑定，用于嵌套退出时还原。
    token = _scope.set(tuple(dict.fromkeys(ids)))
    try:
        # with 内的工作流在这里运行；即使检索抛异常，finally 也会恢复先前范围，防止影响后续查询。
        yield
    finally:
        _scope.reset(token)


# 返回按路径排序的 Path 列表给侧栏和文档选择框。两层通配依次对应摘要目录和文件，顺序与上传时间无关。
def uploads(*, include_archived=False):
    # 星号之后的参数必须写名字，例如 uploads(include_archived=True)，默认只列未移除文件。
    folder = ROOT / "uploads"
    excluded = frozenset() if include_archived else archived_ids()
    return sorted(p for p in folder.glob("*/*")
                  if p.parent.name not in excluded and re.fullmatch("[0-9a-f]{64}", p.parent.name)
                  and p.is_file() and p.resolve() == folder.resolve() / p.parent.name / p.name)


# 接收 API 传来的文件名和解码后字节，返回首次保存的路径。保存成功只表示能解析，搜索仍需已发布的索引。
def save_upload(name, data):
    name = Path(name).name
    if Path(name).suffix.lower() not in {".pdf", ".txt", ".md"} or not data:
        raise ValueError("请选择有内容的 PDF、UTF-8 TXT 或 Markdown 文件。")
    # 按字节去重。同内容换名会沿用旧名，同名但内容不同则进入另一目录。
    folder = ROOT / "uploads" / hashlib.sha256(data).hexdigest()
    # 类似 C++ 作用域锁，离开 with 时自动释放。它与移除、发布共用，不能协调其他进程。
    with _upload_lock:
        if folder.name in archived_ids():
            raise ArchivedError("该文档已移除，请到「文档管理」中恢复。")
        existing = list(folder.glob("*"))
        if existing:
            return existing[0]
        folder.mkdir(parents=True, exist_ok=True)
        # 临时文件位于 uploads 之外，保留扩展名供加载器选择解析方式，通过校验后才移动到最终位置。
        temporary = ROOT / (uuid4().hex + Path(name).suffix)
        temporary.write_bytes(data)
        path = folder / name
        try:
            load_document(str(temporary))
            temporary.replace(path)
        # 校验失败也会清理临时文件；移动成功后原路径已不存在，missing_ok 允许这种正常情况。
        finally:
            temporary.unlink(missing_ok=True)
        return path


# 读取当前索引描述字典，首次未建库返回空字典。现有文件若损坏，JSON 解析异常仍会向上抛出。
def active():
    pointer = ROOT / "active.json"
    return json.loads(pointer.read_text()) if pointer.exists() else {}


# 服务端建库入口传入路径列表，重新编码其中未移除的文件。函数无显式返回，调用方用 active() 查看发布结果。
# paths 可能是一次性生成器。先保序去重，加载和写清单才能使用同一组路径。
def rebuild(paths):
    excluded = archived_ids()
    paths = [p for p in dict.fromkeys(paths) if p.parent.name not in excluded]
    if not paths:
        raise ScopeError("没有可用于建库的文档，请上传或恢复文档。")
    chunks = []
    for path in paths:
        docs = load_document(str(path))
        for doc in docs:
            # 展示用文件名和区分同名文件的内容摘要分别保存。切分前补齐元数据，让每个片段都能回溯。
            doc.metadata["source"] = path.name
            doc.metadata["document_id"] = path.parent.name
            if "page" in doc.metadata:
                # 转换为界面上的第几页。空白页被过滤也保留原始页序，不能用过滤后的列表下标替代。
                doc.metadata["page"] += 1
        # extend 把各文件片段平铺到同一列表；改用 append 会得到嵌套列表，建库接口需要单个 Document 序列。
        chunks.extend(split_documents(docs))
    # 为本轮分配独立路径。写入中途失败时旧入口依然有效，但新目录可能残留。
    version = uuid4().hex
    # 两路索引按同一列表顺序编号；chunk_no 仅在本版本内部唯一，不能拿它跨版本关联旧答案。
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_no"] = i
    build_vectorstore(chunks, str(ROOT / version), reset=False)
    # 两份索引都成功写完才能切换活动版本，任何一步失败都保留原入口。
    hybrid.build(ROOT / version, chunks)
    pointer = ROOT / (version + ".json")
    pointer.write_text(json.dumps({"version": version, "lexical_schema": 1, "embedding": OLLAMA_EMBED_MODEL, "chunks": len(chunks),
                                   "files": [p.parent.name for p in paths]}))
    # 先写完整清单，再用同目录替换发布。可类比切换读指针，但不提供整个建库流程的跨进程事务。
    # 耗时的编码期间允许管理文档。发布前在锁内复查移除名单，避免把刚移除的文件重新发布。
    with _upload_lock:
        if archived_ids().intersection(p.parent.name for p in paths):
            raise ScopeError("建库期间有文档被移除，旧索引仍可用，请重新建库。")
        pointer.replace(ROOT / "active.json")


# 给定问题和检索模式，返回按最终排名排列的 Document 列表。先校验范围和版本再调 _retrieve，失败不自动建库。
def search(question: str, *, mode: str = "hybrid_rerank"):
    """网页和工作流默认取混合重排前四条，评测可显式指定单路或融合。"""
    if mode not in hybrid.MODES or not question.strip():
        raise ValueError("请选择有效检索方案并输入非空问题。")
    # 只读一次活动清单，后面两路索引都从该版本打开，以免查询中途发生切换时混用两个版本。
    info = active()
    ids = _scope.get()
    if ids:
        if not isinstance(info, dict) or info.get("lexical_schema") != 1:
            raise ScopeError("文档范围需要新版索引，请先构建或更新索引。")
        files = info.get("files")
        if not isinstance(files, list) or any(key not in files for key in ids):
            raise ScopeError("文档范围包含未入库的文件，请先更新索引或重新选择。")
    version = info.get("version")
    if not version or not (ROOT / version / "chroma.sqlite3").is_file():
        raise ValueError("请先构建知识库。")
    folder = ROOT / version
    excluded = archived_ids()
    if excluded:
        # 即使原先查全库，也要在两路召回前只允许可用 ID。空元组会触发全库搜索，必须拦截。
        files = info.get("files")
        if info.get("lexical_schema") != 1 or not isinstance(files, list) or not all(
            isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k) for k in files
        ):
            raise ScopeError("旧索引无法安全排除已移除文档，请重建知识库。")
        if excluded.intersection(ids):
            raise ScopeError("所选文档已移除，请调整范围。")
        ids = ids or tuple(k for k in files if k not in excluded)
        if not ids:
            raise ScopeError("没有可检索的文档，请先恢复文档或重新建库。")
    if "lexical_schema" not in info:
        # 旧索引只有向量。继续支持网页问答，显式要求 BM25 时不冒充已完成检索。
        if mode in {"bm25", "hybrid"}:
            raise ValueError("旧索引不支持关键词检索，请先重建知识库。")
        mode = "vector"
    elif info["lexical_schema"] != 1:
        raise ValueError("索引版本不兼容，请重新构建知识库。")
    # 纯关键词检索无需编码问题；其余模式必须让问题向量与建库向量来自相同模型。
    if mode != "bm25" and info.get("embedding", OLLAMA_EMBED_MODEL) != OLLAMA_EMBED_MODEL:
        raise ValueError("Embedding 模型已更改，请重新构建知识库。")

    result = _retrieve(folder, info, question, mode, ids)
    # 若查询前后移除名单不同就丢弃结果，提示重查。这是两次快照比较，不能替代跨进程事务。
    if archived_ids() != excluded:
        raise ScopeError("检索期间文档范围发生变化，请重新查询。")
    return result


# 接收已核验的版本目录、清单、问题、模式和范围；单路可提前返回，混合路径在融合重排后截取前四项。
def _retrieve(folder, info, question, mode, ids):
    from src.llm.selection import measure

    with measure("索引打开与检索（含向量化）"):
        if mode == "bm25":
            return hybrid.lexical(folder, question, 4, ids)
        store = load_vectorstore(str(folder))
        # 两路都先限定候选再取前 k 条。事后过滤会漏掉被未选文件挤出前 k 的结果。
        limit = 4 if mode == "vector" else min(12, info["chunks"])
        # 双星号把字典展开为关键字参数。没有限定范围时不传 filter，指定范围时由 Chroma 按元数据筛选。
        filters = {"filter": {"document_id": {"$in": list(ids)}}} if ids else {}
        dense = store.similarity_search(question, k=limit, **filters)
        if ids and (not dense or any(doc.metadata.get("document_id") not in ids for doc in dense)):
            raise ScopeError("文档范围与向量索引不一致，请更新索引。")
        if mode == "vector":
            return dense
        # 内层计时属于外层总时长的一部分，排查耗时时不能把两者再相加。
        with measure("BM25 与 RRF 融合"):
            ranked = hybrid.fuse(dense, hybrid.lexical(folder, question, limit, ids))
        if mode == "hybrid_rerank":
            with measure("特征重排"):
                ranked = hybrid.rerank(question, ranked)
        return [doc for doc, _ in ranked[:4]]
