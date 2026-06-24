from langchain_openai import ChatOpenAI

from core.config import *


# ==========================================
# LLM Judge
# ==========================================

def get_llm():

    return ChatOpenAI(
        model=MODEL_NAME,
        openai_api_key=API_KEY,
        openai_api_base=BASE_URL,
        temperature=0.1
    )


# ==========================================
# 1. 忠实性评估（Faithfulness）
# ==========================================

def evaluate_faithfulness(question, context, answer):

    llm = get_llm()

    prompt = f"""
你是一个严格的RAG评估器。

请判断回答是否完全基于上下文，不允许推测或编造。

---

【问题】
{question}

【上下文】
{context}

【回答】
{answer}

---

请输出：
1. 是否忠实（是/否）
2. 评分（0-10）
3. 不忠实的地方（如有）
"""

    result = llm.invoke(prompt)

    return result.content


# ==========================================
# 2. 相关性评估（Relevancy）
# ==========================================

def evaluate_relevancy(question, answer):

    llm = get_llm()

    prompt = f"""
你是一个严格的RAG评估器。

请判断回答是否真正回答了问题。

---

【问题】
{question}

【回答】
{answer}

---

请输出：
1. 相关性评分（0-10）
2. 是否直接回答问题（是/否）
3. 改进建议
"""

    result = llm.invoke(prompt)

    return result.content


# ==========================================
# 3. 综合评估
# ==========================================

def evaluate_rag(question, context, answer):

    faith = evaluate_faithfulness(
        question,
        context,
        answer
    )

    rel = evaluate_relevancy(
        question,
        answer
    )

    return {
        "faithfulness": faith,
        "relevancy": rel
    }