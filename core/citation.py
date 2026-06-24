import re


# ==========================================
# 1. 格式化来源（UI展示用）
# ==========================================

def format_sources(docs):

    sources = []

    for i, doc in enumerate(docs, 1):

        sources.append({
            "id": i,
            "source": doc.metadata.get("source", "unknown"),
            "chunk": doc.metadata.get("chunk_index", -1)
        })

    return sources


# ==========================================
# 2. 提取引用编号
# ==========================================

def extract_citations(text):

    return re.findall(r"\[(\d+)\]", text)


# ==========================================
# 3. 验证引用是否有效
# ==========================================

def validate_citations(text, docs):

    citations = extract_citations(text)

    if not citations:
        return {
            "valid": False,
            "message": "未检测到引用"
        }

    max_idx = len(docs)

    invalid = []

    for c in citations:

        idx = int(c)

        if idx < 1 or idx > max_idx:

            invalid.append(idx)

    if invalid:

        return {
            "valid": False,
            "message": f"无效引用编号: {invalid}"
        }

    return {
        "valid": True,
        "message": "引用合法"
    }


# ==========================================
# 4. 强制citation风格修正（可选扩展）
# ==========================================

def enforce_citation_style(answer):

    """
    简单规则：保证所有引用是 [数字]
    """

    answer = re.sub(r"\【(\d+)】", r"[\1]", answer)

    return answer