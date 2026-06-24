import os

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI

def get_llm():
    return ChatOpenAI(
        model=MODEL_NAME,
        openai_api_key=API_KEY,
        openai_api_base=BASE_URL,
        temperature=0.2
    )


# =========================
# LLM
# =========================

API_KEY = os.getenv("API_KEY")

BASE_URL = os.getenv(
    "BASE_URL",
    "https://api.deepseek.com"
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "deepseek-chat"
)


# =========================
# Embedding
# =========================

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-zh-v1.5"
)


# =========================
# Reranker
# =========================

RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    "BAAI/bge-reranker-base"
)


# =========================
# Chroma
# =========================

CHROMA_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    "./knowledge_db"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "knowledge_base"
)


# =========================
# Retrieval
# =========================

TOP_K = int(
    os.getenv("TOP_K", 5)
)


# =========================
# Chunk
# =========================

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100


# =========================
# Context Window
# =========================

MAX_CONTEXT_CHARS = 2500