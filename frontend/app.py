"""
frontend/app.py
Streamlit UI for the RAG system.
Run: streamlit run frontend/app.py
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000/api/v1"

st.set_page_config(page_title="RAG Assistant", page_icon="🔍", layout="wide")
st.title("🔍 RAG Document Assistant")
st.caption("Upload documents and ask questions. Powered by Retrieval Augmented Generation.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Document")
    uploaded = st.file_uploader(
        "Drag a PDF, DOCX, HTML, or TXT file",
        type=["pdf", "docx", "html", "htm", "txt", "md"],
    )
    if uploaded and st.button("Ingest Document", type="primary"):
        with st.spinner("Ingesting..."):
            resp = requests.post(
                f"{API_BASE}/upload-document",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
            )
        if resp.status_code == 201:
            data = resp.json()
            st.success(f"✅ {data['chunks_created']} chunks created from **{data['filename']}**")
        else:
            st.error(f"Upload failed: {resp.text}")

    st.divider()
    st.header("⚙️ Settings")
    top_k = st.slider("Top-K retrieval", 1, 10, 5)
    prompt_variant = st.selectbox("Prompt style", ["default", "concise"])

    st.divider()
    if st.button("Check API Health"):
        try:
            health = requests.get(f"{API_BASE}/health", timeout=5).json()
            st.json(health)
        except Exception as e:
            st.error(f"API unreachable: {e}")

# ── Main query area ───────────────────────────────────────────────────────────
question = st.text_area("Ask a question about your documents", height=80)

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Retrieving and generating..."):
        resp = requests.post(
            f"{API_BASE}/query",
            json={"question": question, "top_k": top_k, "prompt_variant": prompt_variant},
        )

    if resp.status_code == 200:
        data = resp.json()
        st.subheader("Answer")
        st.write(data["answer"])

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Latency", f"{data['total_latency_ms']:.0f} ms")
        col2.metric("Tokens Used", data["total_tokens"])
        col3.metric("Sources Found", len(data["sources"]))

        with st.expander("📄 Retrieved Sources"):
            for i, src in enumerate(data["sources"], 1):
                st.markdown(f"**Source {i}** — `{src['file_name']}` (score: {src['score']:.3f})")
                st.caption(src["excerpt"])
    else:
        st.error(f"Query failed ({resp.status_code}): {resp.text}")
