from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)

from core.config import *


# ==========================================
# Session Store
# ==========================================

_session_store = {}


# ==========================================
# Get Session History
# ==========================================

def get_session_history(session_id: str):

    if session_id not in _session_store:

        _session_store[session_id] = InMemoryChatMessageHistory()

    return _session_store[session_id]


# ==========================================
# Memory Wrapper
# ==========================================

def add_memory_to_chain(chain):

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history"
    )


# ==========================================
# Clear Memory
# ==========================================

def clear_memory(session_id: str = "default"):

    if session_id in _session_store:

        _session_store[session_id].clear()


# ==========================================
# Get Memory Size
# ==========================================

def get_memory_size(session_id: str = "default"):

    if session_id not in _session_store:

        return 0

    return len(
        _session_store[session_id].messages
    )