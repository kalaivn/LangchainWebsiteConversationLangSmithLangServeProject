"""Streamlit presentation layer; all RAG processing remains in the backend."""
import uuid

import requests
import streamlit as st

st.set_page_config(page_title="Modular Website RAG", page_icon="🌐", layout="wide")
st.title("🌐 Modular Website RAG Assistant")
st.caption("LangChain · ChatGroq · Chroma · RunnableWithMessageHistory · LangServe")

# A stable ID is generated once per browser session. All turns in that chat use it.
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

with st.sidebar:
    st.header("Backend connection")
    backend_url = st.text_input(
        "FastAPI URL", value="http://127.0.0.1:8000"
    ).strip().rstrip("/")

    st.divider()
    st.header("Website ingestion")
    website_url = st.text_input(
        "Public website URL", value="https://www.langchain.com/"
    )

    if st.button("Index website", type="primary", use_container_width=True):
        with st.spinner("Loading website, splitting text and indexing vectors..."):
            try:
                response = requests.post(
                    f"{backend_url}/api/ingest",
                    json={"url": website_url},
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()
                st.success(result.get("message", "Website indexed."))
                st.write(f"Pages loaded: {result.get('pages_loaded', 0)}")
                st.write(f"Chunks created: {result.get('chunks_created', 0)}")
                # Start a new conversation after switching the active website.
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.chat_messages = []
            except requests.RequestException as exc:
                st.error(f"Website indexing failed: {exc}")
                if getattr(exc, "response", None) is not None:
                    st.code(exc.response.text)

    st.divider()
    st.header("Conversation")
    st.caption(f"Session ID: {st.session_state.session_id[:8]}…")
    if st.button("New conversation", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
        st.rerun()

    st.divider()
    st.markdown(
        f"[Backend health]({backend_url}/api/health)  \n"
        f"[Swagger API docs]({backend_url}/docs)  \n"
        f"[LangServe playground]({backend_url}/rag_chat/playground/)"
    )

# Render only the UI transcript. The authoritative conversation history is
# stored in the backend's SessionHistoryRepository using session_id.
for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the indexed website...")
if question:
    st.session_state.chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving website passages and asking Groq..."):
            try:
                # LangServe request shape: input is the chain input; session_id
                # lives under config.configurable for RunnableWithMessageHistory.
                payload = {
                    "input": {"question": question},
                    "config": {
                        "configurable": {"session_id": st.session_state.session_id}
                    },
                }
                response = requests.post(
                    f"{backend_url}/rag_chat/invoke",
                    json=payload,
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                output = result.get("output", result)
                answer = output.get("answer", str(output))
                st.markdown(answer)
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": answer}
                )
            except requests.RequestException as exc:
                error_message = f"The backend request failed: {exc}"
                if getattr(exc, "response", None) is not None:
                    error_message += f"\n\n{exc.response.text}"
                st.error(error_message)
