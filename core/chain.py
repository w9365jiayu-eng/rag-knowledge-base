from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableBranch
from langchain_openai import ChatOpenAI

from core.config import *
from core.retriever import (
    get_history_aware_retriever,
    rerank_documents,
    is_context_insufficient
)
from core.memory import get_session_history

from core.citation import validate_citations, enforce_citation_style

from langchain.agents import create_tool_calling_agent, AgentExecutor
from core.tools import tools

# =========================================================
# LLM
# =========================================================

from core.config import get_llm

llm = get_llm()

llm_with_tools = llm.bind_tools(tools)

parser = StrOutputParser()


# =========================================================
# Router
# =========================================================

def classify_question(x):
    text = x["input"].strip()
    text_lower = text.lower()

    # 明确代码问题
    code_keywords = [
        "代码",
        "报错",
        "bug",
        "python",
        "streamlit",
        "traceback",
        "error",
        "exception",
        ".py",
        "import ",
        "def ",
        "class "
    ]

    if any(k in text_lower for k in code_keywords):
        return "code"

    # 明确闲聊
    chat_keywords = [
        "你好",
        "谢谢",
        "你是谁",
        "hello",
        "hi"
    ]

    if text_lower in chat_keywords:
        return "chat"

    # 默认全部走知识库
    return "knowledge"
# =========================================================
# Prompts
# =========================================================

KNOWLEDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是企业级知识库助手。\n"
     "1. 只能基于资料回答\n"
     "2. 不允许编造\n"
     "3. 必须带引用[1][2]\n"
     "4. 不足要说明"),
    MessagesPlaceholder("chat_history"),
    ("human", "资料:\n{context}\n\n问题:\n{input}")
])


# =========================================================
# Knowledge Pipeline
# =========================================================

def retrieve_step(x):
    session_id = x.get("session_id", "default")
    history = get_session_history(session_id)

    retriever = get_history_aware_retriever()

    docs = retriever.invoke({
        "input": x["input"],
        "chat_history": history.messages
    })

    return {
        **x,
        "docs": docs,
        "chat_history": history.messages
    }


def rerank_step(x):
    docs = x.get("docs", [])

    if not docs:
        return {**x, "docs": []}

    docs = rerank_documents(x["input"], docs)
    return {**x, "docs": docs}


def context_step(x):
    docs = x.get("docs", [])

    context = ""

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        chunk = doc.metadata.get("chunk_index", "n/a")

        context += f"\n[{i}] {source}(chunk {chunk})\n{doc.page_content}\n"

    return {
        **x,
        "context": context,
        "docs": docs
    }

def insufficient_guard_step(x):
    docs = x.get("docs", [])

    if is_context_insufficient(docs):
        return {
            **x,
            "answer": "根据当前知识库资料，无法可靠回答该问题。请补充相关文档后再提问。",
            "citation_valid": {
                "valid": False,
                "message": "资料不足，未生成引用"
            },
            "skip_llm": True
        }

    return {**x, "skip_llm": False}


def llm_step(x):
    if x.get("skip_llm"):
        return x

    prompt = KNOWLEDGE_PROMPT.format_messages(
        input=x["input"],
        context=x["context"],
        chat_history=x["chat_history"]
    )

    result = llm.invoke(prompt)

    return {
        **x,
        "answer": result.content
    }


def citation_step(x):
    if x.get("skip_llm"):
        return x

    answer = enforce_citation_style(x["answer"])
    valid = validate_citations(answer, x["docs"])

    return {
        **x,
        "answer": answer,
        "citation_valid": valid,
        "docs": x["docs"],
        "context": x.get("context", "")
    }


# =========================================================
# Chains
# =========================================================

knowledge_chain = (
    RunnableLambda(retrieve_step)
    | RunnableLambda(rerank_step)
    | RunnableLambda(context_step)
    | RunnableLambda(insufficient_guard_step)
    | RunnableLambda(llm_step)
    | RunnableLambda(citation_step)
)

CODE_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是高级Python工程师。"
     "当用户需要你查看项目文件时，可以使用 read_project_file_tool。"
     "当用户需要数学计算时，可以使用 calculate_tool。"
     "当用户需要外部公开信息时，可以使用 web_search_tool。"
     "最终输出要清晰、可运行、可解释。"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad")
])

code_agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=CODE_AGENT_PROMPT
)

code_executor = AgentExecutor(
    agent=code_agent,
    tools=tools,
    verbose=True,
    return_intermediate_steps=True
)

code_chain = (
    RunnableLambda(lambda x: code_executor.invoke(x))
    | RunnableLambda(lambda x: {
        "answer": x["output"],
        "tool_steps": x.get("intermediate_steps", []),
        "docs": [],
        "context": "",
        "citation_valid": None
    })
)

CHAT_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个友好的AI助手。"
     "普通闲聊可以直接回答。"
     "如果问题需要外部公开信息，可以使用 web_search_tool。"
     "当用户需要数学计算时，必须使用 calculate_tool。"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad")
])

chat_agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=CHAT_AGENT_PROMPT
)

chat_executor = AgentExecutor(
    agent=chat_agent,
    tools=tools,
    verbose=True,
    return_intermediate_steps=True
)

chat_chain = (
    RunnableLambda(lambda x: chat_executor.invoke(x))
    | RunnableLambda(lambda x: {
        "answer": x["output"],
        "tool_steps": x.get("intermediate_steps", []),
        "docs": [],
        "context": "",
        "citation_valid": None
    })
)


# =========================================================
# Router
# =========================================================

branch_chain = RunnableBranch(
    (lambda x: x["route"] == "code", code_chain),
    (lambda x: x["route"] == "chat", chat_chain),
    knowledge_chain
)


# =========================================================
# Memory wrapper
# =========================================================

def run_with_memory(question: str, session_id: str = "default"):
    history = get_session_history(session_id)

    inputs = {
        "input": question,
        "chat_history": history.messages,
        "session_id": session_id
    }

    route = classify_question(inputs)

    print(f"\n[Router] route = {route}\n")

    if route == "knowledge":
        result = knowledge_chain.invoke(inputs)

    elif route == "code":
        result = code_chain.invoke(inputs)

    elif route == "chat":
        result = chat_chain.invoke(inputs)

    else:
        route = "knowledge"
        result = knowledge_chain.invoke(inputs)

    answer = result.get("answer", "")

    history.add_user_message(question)
    history.add_ai_message(answer)

    result["route"] = route

    return result
# =========================================================
# API for UI
# =========================================================

def run_rag_with_sources(
    query: str = None,
    session_id: str = "default",
    question: str = None
):
    """
    同时兼容：
    1. test.py:
       run_rag_with_sources(query=question, session_id=session_id)

    2. app.py:
       run_rag_with_sources(prompt, st.session_state.session_id)
    """

    real_question = query or question

    if not real_question:
        raise ValueError("必须传入 query 或 question")

    result = run_with_memory(
        question=real_question,
        session_id=session_id
    )

    route = result.get("route", "knowledge")
    docs = result.get("docs", [])

    if route == "knowledge":
        insufficient = is_context_insufficient(docs)
    else:
        insufficient = False

    sources = []

    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}

        source = metadata.get("source", "unknown")

        chunk = metadata.get(
            "chunk",
            metadata.get(
                "chunk_id",
                metadata.get("chunk_index", "unknown")
            )
        )

        sources.append({
            "id": i,
            "source": source,
            "chunk": chunk
        })

    citation_result = result.get("citation_valid")

    return {
        # app.py 和 test.py 都需要
        "answer": result.get("answer", ""),
        "sources": sources,
        "insufficient": insufficient,
        "tool_steps": result.get("tool_steps", []),
        "route": route,

        # app.py 需要
        "documents": docs,
        "context": result.get("context", ""),

        # test.py 用 citation
        "citation": citation_result,

        # 保留 citation_valid，避免其他地方用这个字段
        "citation_valid": citation_result
    }