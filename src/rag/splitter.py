from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(
    documents,
    chunk_size: int = 500,
    chunk_overlap: int = 70,
    separators: list[str] | None = None,
):
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    if separators is None:
        separators = ["\n\n", "\n", "。", "！", "？", "；", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    return splitter.split_documents(documents)