import os
import sys

# Ensure project root is in sys.path so src imports work reliably
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import streamlit as st
from src.chat import get_qa_chain

# --- Page Configuration ---
st.set_page_config(
    page_title="Multi-PDF Study Buddy | Local RAG",
    page_icon="📚",
    layout="wide"
)

# Estimated total tokens across all indexed graduate study PDFs in ChromaDB
ESTIMATED_CORPUS_TOKENS = 63500

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "total_tokens_saved" not in st.session_state:
    st.session_state["total_tokens_saved"] = 0

if "qa_chain" not in st.session_state:
    with st.spinner("🧠 Connecting to local vector store & hybrid retriever..."):
        st.session_state["qa_chain"] = get_qa_chain()

# --- Sidebar: Token Economics & Cloud Cost Dashboard ---
with st.sidebar:
    st.header("⚡ Token Economics & Cloud Comparison")
    st.caption("How Local RAG eliminates the Claude/ChatGPT free-tier lockout")
    
    # Live Session Metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Corpus Size", value=f"{ESTIMATED_CORPUS_TOKENS:,} tkn")
    with col2:
        num_turns = len([m for m in st.session_state["messages"] if m["role"] == "user"])
        st.metric(label="Chat Turns", value=num_turns)
        
    st.metric(
        label="🛡️ Cumulative Cloud Tokens Bypassed",
        value=f"{st.session_state['total_tokens_saved']:,} tkn",
        help="Tokens you would have burned on Claude/ChatGPT free-tier by re-uploading full course PDFs each turn."
    )
    
    st.divider()
    
    # Explainer: The Compounding Context Problem
    st.subheader("💡 Why Free Claude Locks You Out")
    st.markdown(
        """
        **1. The 'PDF Bomb':**
        Uploading a 30-page syllabus or slide deck sends **~60,000 tokens** on *every single prompt*.
        
        **2. The $O(N^2)$ History Snowball:**
        On Claude/ChatGPT, every turn resends:
        `[Full PDF] + [Q1] + [A1] + [Q2] + [A2]...`
        By Question 3, you have re-read **180,000+ tokens**, draining your hourly quota bucket in minutes.
        
        **3. The Local RAG Solution:**
        Instead of stuffing entire PDFs into memory, our hybrid retriever extracts **only the top 3–5 relevant chunks (~800 tokens)**. 
        
        **Result:** **98% token reduction** + 100% private & unlimited on your Mac!
        """
    )
    
    st.divider()
    st.success("💻 **Host Architecture:** Apple Silicon M2 Native (ARM64)\n\n🔒 **Privacy:** 100% Local (Zero data leaves your device)")

# --- Main Interface ---
st.title("🤖 Multi-PDF Study Buddy RAG")
st.markdown(
    "Query your GMU technical course materials with **hybrid search** (BM25 Keyword + Dense Vector Retrieval) "
    "powered locally by **Llama 3** and **ChromaDB**."
)

# Render past chat messages
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        # If this assistant message has retrieved sources, show them in an expander
        if "sources" in msg and msg["sources"]:
            with st.expander(f"📚 Retrieved Context ({len(msg['sources'])} chunks, ~{msg.get('context_tokens', 0)} tokens)"):
                for idx, doc in enumerate(msg["sources"], 1):
                    src_file = os.path.basename(doc.metadata.get("source", "Unknown Document"))
                    page_num = doc.metadata.get("page", "N/A")
                    st.markdown(f"**Chunk {idx}:** `{src_file}` (Page {page_num})")
                    st.text(doc.page_content.strip()[:350] + ("..." if len(doc.page_content) > 350 else ""))
                st.caption(f"⚡ Token Savings on this turn: **{msg.get('savings_pct', 98.0):.1f}%** vs. sending full raw PDFs.")

# User Input
prompt = st.chat_input("Ask a question about your course materials (syllabi, cheat sheets, textbooks)...")

if prompt:
    # 1. Render and record user message
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    # 2. Invoke QA Chain
    with st.spinner("🤖 Searching indexed chunks and generating answer..."):
        result = st.session_state["qa_chain"].invoke({"question": prompt})
        
    answer = result.get("answer", "")
    sources = result.get("source_documents", [])
    
    # Calculate token efficiency for this turn
    context_chars = sum(len(doc.page_content) for doc in sources)
    context_tokens = max(1, context_chars // 4)
    turn_saved = max(0, ESTIMATED_CORPUS_TOKENS - context_tokens)
    savings_pct = (turn_saved / ESTIMATED_CORPUS_TOKENS) * 100
    
    # Update cumulative savings
    st.session_state["total_tokens_saved"] += turn_saved

    # 3. Render Assistant Response
    with st.chat_message("assistant"):
        st.write(answer)
        if sources:
            with st.expander(f"📚 Retrieved Context ({len(sources)} chunks, ~{context_tokens} tokens)"):
                for idx, doc in enumerate(sources, 1):
                    src_file = os.path.basename(doc.metadata.get("source", "Unknown Document"))
                    page_num = doc.metadata.get("page", "N/A")
                    st.markdown(f"**Chunk {idx}:** `{src_file}` (Page {page_num})")
                    st.text(doc.page_content.strip()[:350] + ("..." if len(doc.page_content) > 350 else ""))
                st.caption(f"⚡ Token Savings on this turn: **{savings_pct:.1f}%** vs. full corpus prompt injection.")

    # 4. Save response to session state
    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "context_tokens": context_tokens,
        "savings_pct": savings_pct
    })
