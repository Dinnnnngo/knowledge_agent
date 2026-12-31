# 历史入口：test_retriever.py 与 test_qa.py 通过此包装器使用 LangChain Retriever。
# 先读 vectorstore.py，再对照 library._retrieve。V3 向量召回直接调用 similarity_search，调这里的 k 不会改变线上路径。
# 接收已打开的向量库及检索配置，返回可调用 invoke(问题) 的对象；这里尚未发起检索。
def get_retriever(vectordb, k: int = 4, search_type: str = "similarity", search_kwargs: dict | None = None): # 返回前几个结果 k  搜索类型：similarity
    kwargs = {"k": k}
    # 在新字典中合并额外选项，同名键以后传入的值为准。例如传入 {"k": 2} 会覆盖默认的 4。
    if search_kwargs:
          kwargs.update(search_kwargs)

    # 此处返回 LangChain 检索器，由调用方执行查询；它没有组合 V3 的 BM25、融合和规则重排。
    return vectordb.as_retriever(search_type = search_type, search_kwargs = kwargs)