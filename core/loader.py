import os
import tempfile
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from core.config import *


# =====================================================
# Embedding（单例）
# =====================================================

_embedding = None

def get_embedding():
    global _embedding

    if _embedding is None:
        _embedding = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

    return _embedding


# =====================================================
# Vector DB（单例）
# =====================================================

_vector_store = None

def get_vector_store():
    global _vector_store

    if _vector_store is None:
        _vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_PATH,
            embedding_function=get_embedding()
        )

    return _vector_store


# =====================================================
# Text Splitter
# =====================================================

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        "。",
        "！",
        "？",
        ".",
        " ",
        ""
    ]
)


# =====================================================
# 工具：清洗文件名
# =====================================================

def clean_filename(name: str):
    return os.path.splitext(name)[0]


# =====================================================
# 生成 Chunk 唯一ID（⭐去重核心）
# =====================================================

def make_chunk_id(doc: Document):

    text = doc.page_content
    source = doc.metadata.get("source", "")

    raw = source + text

    return hashlib.md5(raw.encode("utf-8")).hexdigest()


# =====================================================
# TXT Loader
# =====================================================

def load_txt(content, filename):

    filename = clean_filename(filename)

    return [
        Document(
            page_content=content,
            metadata={
                "source": filename,
                "doc_name": filename
            }
        )
    ]


# =====================================================
# MD Loader
# =====================================================

def load_md(content, filename):

    filename = clean_filename(filename)

    return [
        Document(
            page_content=content,
            metadata={
                "source": filename,
                "doc_name": filename
            }
        )
    ]


# =====================================================
# PDF Loader（修复版）
# =====================================================

def load_pdf(uploaded_file):

    filename = clean_filename(uploaded_file.name)

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp:

        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    loader = PyPDFLoader(temp_path)
    pages = loader.load()

    os.remove(temp_path)

    # 修复 metadata
    for page in pages:
        page.metadata["source"] = filename
        page.metadata["doc_name"] = filename

    return pages


# =====================================================
# Split Documents（chunk编号修复版）
# =====================================================

def split_documents(documents):

    chunks = _splitter.split_documents(documents)

    doc_counter = {}

    for doc in chunks:

        source = doc.metadata.get("source", "unknown")

        if source not in doc_counter:
            doc_counter[source] = 0
        else:
            doc_counter[source] += 1

        doc.metadata["chunk_index"] = doc_counter[source]

    return chunks


# =====================================================
# 入库（⭐去重版本）
# =====================================================

def ingest_documents(documents):

    vector_store = get_vector_store()

    chunks = split_documents(documents)

    ids = [make_chunk_id(doc) for doc in chunks]

    vector_store.add_documents(
        documents=chunks,
        ids=ids   # ⭐关键：防止重复入库
    )

    return len(chunks)


# =====================================================
# 上传入口
# =====================================================

def ingest_uploaded_file(uploaded_file):

    suffix = uploaded_file.name.split(".")[-1].lower()

    if suffix == "pdf":
        documents = load_pdf(uploaded_file)

    elif suffix == "txt":
        content = uploaded_file.read().decode("utf-8")
        documents = load_txt(content, uploaded_file.name)

    elif suffix == "md":
        content = uploaded_file.read().decode("utf-8")
        documents = load_md(content, uploaded_file.name)

    else:
        raise ValueError(f"不支持的文件类型: {suffix}")

    return ingest_documents(documents)


# =====================================================
# DB统计
# =====================================================

def get_document_count():

    vector_store = get_vector_store()

    return vector_store._collection.count()