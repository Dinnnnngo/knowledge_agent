def get_retriever(vectordb, k: int = 4, search_type: str = "similarity", search_kwargs: dict | None = None): # 返回前几个结果 k  搜索类型：similarity
    kwargs = {"k": k}
    if search_kwargs:
          kwargs.update(search_kwargs)

    return vectordb.as_retriever(search_type = search_type, search_kwargs = kwargs)