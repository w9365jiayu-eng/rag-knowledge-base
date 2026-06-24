import streamlit as st
import uuid

from core.loader import (
    ingest_uploaded_file,
    get_document_count
)

from core.chain import (
    run_rag_with_sources
)

from core.memory import (
    clear_memory,
    get_memory_size
)

from core.citation import (
    validate_citations
)

from core.evaluator import (
    evaluate_rag
)

# ==========================================
# 页面配置
# ==========================================

st.set_page_config(
    page_title="Enterprise RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 样式
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #f7f9fc;
    color: #111;
}
[data-testid="stSidebar"] {
    background-color: #ffffff;
}
h1, h2, h3 {
    color: #111;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# Session ID（关键：多用户隔离）
# ==========================================

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 侧边栏
# ==========================================

with st.sidebar:

    st.title("📚 RAG 知识库系统")

    st.divider()

    # 清空对话
    if st.button("🧹 清空对话记忆"):

        st.session_state.messages = []

        clear_memory(st.session_state.session_id)

        st.rerun()

    st.divider()

    # 文档上传
    st.header("📄 文档入库")

    uploaded_file = st.file_uploader(
        "上传 PDF / TXT / MD",
        type=["pdf", "txt", "md"]
    )

    if uploaded_file:

        if st.button("📥 入库"):

            try:

                count = ingest_uploaded_file(uploaded_file)

                st.success(f"✅ 入库成功：{count} chunks")

            except Exception as e:

                st.error(f"❌ 入库失败：{str(e)}")

    st.divider()

    st.metric(
        "📦 知识库文档数",
        get_document_count()
    )

    st.metric(
        "💬 当前会话长度",
        get_memory_size(st.session_state.session_id)
    )

# ==========================================
# 主标题
# ==========================================

st.title("📚 Enterprise RAG Assistant")
st.caption("LangChain + Hybrid Retrieval + Rerank + Memory + Citation")

# ==========================================
# 历史消息显示
# ==========================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])

# ==========================================
# 用户输入
# ==========================================

prompt = st.chat_input("请输入你的问题...")

if prompt:

    # 用户消息
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # ======================================
    # 调用 RAG Chain
    # ======================================

    with st.chat_message("assistant"):

        with st.spinner("🤖 思考中..."):

            result = run_rag_with_sources(
                prompt,
                st.session_state.session_id
            )

            answer = result["answer"]

            sources = result["sources"]

            docs = result["documents"]
            
            context = result["context"]

            insufficient = result["insufficient"]

            # 输出答案
            st.markdown(answer)

            tool_steps = result.get("tool_steps", [])

            if tool_steps:
                st.divider()
                st.markdown("### 🛠 工具调用过程")

                for i, step in enumerate(tool_steps, 1):
                    action, observation = step

                    with st.expander(f"工具 {i}: {action.tool}", expanded=False):
                        st.markdown("**工具输入：**")
                        st.code(action.tool_input)

                        st.markdown("**工具返回：**")
                        st.code(str(observation))

            # ======================
            # Citation Validation
            # ======================
            citation_result = result.get("citation")
            
            st.divider()

            st.markdown("### 🔍 引用验证")

            if citation_result:
                if citation_result["valid"]:
                    st.success(citation_result["message"])
                else:
                    st.error(citation_result["message"])
            else:
                st.info("当前模式不需要引用验证（代码/闲聊分支）")

            # ======================
            # RAG Evaluation
            # ======================

            with st.expander(
                "📊 RAG评估结果",
                expanded=False
            ):

                if context and result["sources"]:
                    with st.expander("📊 RAG评估结果"):

                        eval_result = evaluate_rag(
                            question=prompt,
                            context=context,
                            answer=answer
                        )

                        st.markdown("#### Faithfulness")
                        st.markdown(eval_result["faithfulness"])

                        st.markdown("#### Relevancy")
                        st.markdown(eval_result["relevancy"])

            # 来源展示
            st.divider()

            st.markdown("### 📎 来源")

            for i, s in enumerate(sources, 1):

                st.markdown(
                    f"[{i}] {s['source']} (chunk {s['chunk']})"
                )

            # 资料不足提示
            if insufficient:

                st.warning("⚠ 当前资料可能不足，回答可能不完整")

    # ======================================
    # 保存历史
    # ======================================

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })