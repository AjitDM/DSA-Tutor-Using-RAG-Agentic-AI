import streamlit as st
from ingestion import pdf_to_page_assets
from vector_store import build_dual_documents, HybridStore
from agent import build_agent

st.set_page_config(page_title="Agentic RAG App", layout="wide")
st.title("🤖 Agentic AI with RAG + Web Search")

# --- Session state ---
if "agent" not in st.session_state:
    st.session_state["agent"] = None
if "history" not in st.session_state:
    st.session_state["history"] = []

# --- File upload ---
uploaded_file = st.file_uploader("Upload a PDF of images", type=["pdf"])

if uploaded_file is not None and st.session_state["agent"] is None:
    with st.spinner("Processing PDF..."):
        # Save uploaded file temporarily
        temp_path = f"/tmp/{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        # Ingest PDF
        assets = pdf_to_page_assets(temp_path)
        docs = build_dual_documents(assets)
        store = HybridStore(docs, assets)
        st.session_state["agent"] = build_agent(store)

        st.success("PDF ingested and agent ready!")

# --- Chat UI ---
if st.session_state["agent"]:
    query = st.text_input("Ask me anything:", "")
    if st.button("Submit") and query:
        with st.spinner("Thinking..."):
            answer = st.session_state["agent"].run(query)
        st.session_state["history"].append((query, answer))

    # Display chat history
    for q, a in st.session_state["history"]:
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Agent:** {a}")
        st.markdown("---")
else:
    st.info("Upload a PDF to start chatting with your agent.")
