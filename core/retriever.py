import numpy as np

from sentence_transformers import CrossEncoder

from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

from langchain_core.documents import Document

from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from core.loader import get_vector_store
from core.config import *
from core.config import get_llm


# =========================================================
# Reranker
# =========================================================

_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


# =========================================================
# Vector Retriever
# =========================================================

def build_vector_retriever():
    vector_store = get_vector_store()
    return vector_store.as_retriever(search_kwargs={"k": TOP_K * 3})


# =========================================================
# BM25 Retriever
# =========================================================

def build_bm25_retriever():
    vector_store = get_vector_store()
    docs = vector_store.get()

    documents = [
        Document(page_content=t, metadata=m)
        for t, m in zip(docs["documents"], docs["metadatas"])
    ]

    bm25 = BM25Retriever.from_documents(documents)
    bm25.k = TOP_K * 3

    return bm25


# =========================================================
# Hybrid Retriever
# =========================================================

def build_hybrid_retriever():
    return EnsembleRetriever(
        retrievers=[build_bm25_retriever(), build_vector_retriever()],
        weights=[0.5, 0.5]
    )


# =========================================================
# 🔥 LangChain 内置 History-Aware Retriever（核心）
# =========================================================

_history_retriever = None

def get_history_aware_retriever():

    global _history_retriever

    if _history_retriever is None:

        llm = get_llm()
        base_retriever = build_hybrid_retriever()

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "根据对话历史，将用户问题改写成一个独立完整的问题。"
             "不要回答，只做改写。"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        _history_retriever = create_history_aware_retriever(
            llm=llm,
            retriever=base_retriever,
            prompt=prompt
        )

    return _history_retriever


# =========================================================
# Rerank
# =========================================================

def rerank_documents(query, documents, top_k=TOP_K):

    if not documents:
        return []

    reranker = get_reranker()

    pairs = [(query, d.page_content) for d in documents]
    scores = reranker.predict(pairs)

    ranked = np.argsort(scores)[::-1]

    results = []

    for i in ranked[:top_k]:
        doc = documents[i]
        doc.metadata["rerank_score"] = float(scores[i])
        results.append(doc)

    return results


# =========================================================
# Context check
# =========================================================

def is_context_insufficient(documents, threshold=0.15):

    if not documents:
        return True

    scores = [d.metadata.get("rerank_score", 0) for d in documents]
    return np.mean(scores) < threshold


# =========================================================
# Normal retrieval (备用)
# =========================================================

# def retrieve_documents(query):

#     docs = build_hybrid_retriever().invoke(query)
#     docs = rerank_documents(query, docs)

#     return {
#         "documents": docs,
#         "insufficient": is_context_insufficient(docs)
#     }