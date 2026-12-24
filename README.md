# Modular Website RAG Assistant

A modular learning project built with **LangChain + Groq + Chroma + LangServe + FastAPI + Streamlit**.

It demonstrates:

- `WebBaseLoader` for loading a public website.
- `RecursiveCharacterTextSplitter` for chunking the page content.
- Local Hugging Face embeddings (`all-MiniLM-L6-v2`) and persistent Chroma storage.
- `ChatGroq` from `langchain-groq` as the chat model (no OpenAI key required).
- A modular retrieval-augmented generation (RAG) chain using LCEL.
- `RunnableWithMessageHistory` with per-session in-memory conversation history.
- `trim_messages` to keep recent history within an approximate token budget.
- LangSmith tracing through environment variables.
- LangServe routes registered on a FastAPI app.
- A Streamlit frontend that calls the backend over HTTP.

> **Version note:** This project intentionally pins a compatible LangChain 0.3-era stack because it combines LangServe and `RunnableWithMessageHistory`, as requested for learning. LangServe has been deprecated by its maintainers, who recommend LangGraph Platform for new deployments. The current `langchain-groq` release line targets LangChain Core 1.x, so this project uses the compatible 0.3.x integration release. Treat this as a learning project, not a production deployment template.

## Architecture

```text
frontend/streamlit_app.py
        |
        | HTTP: POST /rag_chat/invoke
        v
backend/main.py  (FastAPI)
   |                 |
   |                 +-- /api/health
   |                 +-- /api/ingest
   |
   +-- LangServe add_routes("/rag_chat")
             |
             v
backend/chains/conversational_rag.py
   |          |                 |
   |          |                 +--> memory/session_history.py
   |          |                 +--> memory/message_trimmer.py
   |          |
   |          +--> retrieval/website_retriever.py
   |                         |
   |                         v
   |                vectorstores/chroma_store.py
   |                         |
   |                         v
   |                  persistent Chroma
   |
   +--> prompts/rag_prompt.py --> llm/model_factory.py --> ChatGroq

/api/ingest --> ingestion/website_ingestion_service.py
                    |          |
                    |          +--> RecursiveCharacterTextSplitter
                    +--> WebBaseLoader
                               |
                               v
                      vectorstores/chroma_store.py
                               ^
                               |
                 embeddings/embedding_factory.py
                 Hugging Face local embeddings

LangSmith traces the runnable/model execution when tracing is enabled.
```

## Folder structure

```text
langchain_website_rag_project/
├── backend/
│   ├── api/routes/                 # FastAPI endpoints
│   ├── chains/                     # LCEL chain composition
│   ├── config/                     # Environment and app settings
│   ├── embeddings/                 # Embedding model factory
│   ├── ingestion/                  # Website loading and splitting
│   ├── llm/                        # Groq model factory
│   ├── memory/                     # Session history and message trimming
│   ├── prompts/                    # Prompt templates
│   ├── retrieval/                  # Retriever/context formatting
│   ├── vectorstores/               # Chroma lifecycle and persistence
│   ├── container.py                # Dependency composition root
│   └── main.py                     # FastAPI + LangServe entry point
├── frontend/
│   └── streamlit_app.py             # UI only; calls backend HTTP endpoints
├── data/chroma_db/                  # Created automatically after ingestion
├── .env.example
├── .gitignore
└── requirements.txt
```

## Prerequisites

- Python 3.11 recommended.
- A Groq API key from the [Groq Console](https://console.groq.com/keys).
- A LangSmith API key is optional. Without it, the application can run without hosted tracing.
- Internet access for loading websites and downloading the Hugging Face embedding model on first run.

## 1. Create the environment

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

## 2. Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first creation of the local embedding model may download model files. It does not use an OpenAI API.

## 3. Configure `.env`

Copy `.env.example` to `.env` and set your Groq key. Set the LangSmith values only if you want tracing.

```env
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=openai/gpt-oss-20b

# Optional LangSmith tracing for this pinned LangChain 0.3 stack
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=modular-website-rag
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com

# Local settings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_PERSIST_DIRECTORY=data/chroma_db
CHROMA_COLLECTION_NAME=website_rag
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RETRIEVER_K=4
MAX_HISTORY_TOKENS=1200
```

Never commit `.env` or expose API keys in screenshots, logs, source control, or public repositories.

## 4. Run the backend

From the project root:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URLs:

- Health check: http://127.0.0.1:8000/api/health
- Swagger documentation: http://127.0.0.1:8000/docs
- LangServe route: http://127.0.0.1:8000/rag_chat
- LangServe playground: http://127.0.0.1:8000/rag_chat/playground/

Keep this terminal running.

## 5. Run the Streamlit frontend

Open a second terminal, activate the same virtual environment, and run:

```bash
streamlit run frontend/streamlit_app.py
```

Open the local Streamlit URL printed in the terminal (normally http://localhost:8501).

## 6. Try the application

1. Paste a public website URL in the Streamlit sidebar, such as `https://www.langchain.com/`.
2. Select **Index website**. The backend downloads the page, splits it, embeds the chunks locally, and stores them in Chroma.
3. Ask a question based on the website.
4. Ask a follow-up question. Streamlit keeps the same `session_id`, and the backend loads that session's message history.
5. Select **New conversation** to start a new session.

This example indexes one active website at a time. Indexing a new website replaces the previous active Chroma collection. `WebBaseLoader` reads server-returned HTML; it may not extract content rendered only by JavaScript or pages that block automated requests.

## How the code is separated

| Module | Responsibility |
|---|---|
| `config/settings.py` | Reads environment variables and centralizes configuration. |
| `embeddings/embedding_factory.py` | Creates the local Hugging Face embedding model. |
| `llm/model_factory.py` | Creates the `ChatGroq` model. |
| `vectorstores/chroma_store.py` | Creates, replaces, loads and retrieves the persistent Chroma collection. |
| `ingestion/website_ingestion_service.py` | Loads website HTML, splits documents, and passes chunks to Chroma. |
| `retrieval/website_retriever.py` | Retrieves matching chunks and formats source-aware context. |
| `memory/session_history.py` | Stores history separately for each session ID. |
| `memory/message_trimmer.py` | Keeps recent messages under an approximate history-token budget. |
| `prompts/rag_prompt.py` | Owns the assistant's RAG prompt. |
| `chains/conversational_rag.py` | Composes retrieval, trimmed history, prompt, model and parser with LCEL. |
| `container.py` | Wires the services together (dependency composition root). |
| `api/routes/` | Exposes health and ingestion HTTP endpoints. |
| `main.py` | Creates FastAPI and registers the LangServe runnable. |
| `frontend/streamlit_app.py` | Provides the user interface and calls HTTP APIs. |

## Important concepts to understand

### 1. RAG ingestion flow

`WebBaseLoader` returns LangChain `Document` objects. The text splitter creates overlapping chunks. `HuggingFaceEmbeddings` converts each chunk into a vector, and `Chroma` persists the vectors locally. The Groq model is **not** used to create embeddings; it is used only for chat completion.

### 2. Retrieval flow

The retriever receives the current question and searches Chroma for the top `RETRIEVER_K` semantically similar chunks. The retrieval service formats the chunks and source URLs into the `{context}` variable in the prompt.

### 3. RunnableWithMessageHistory

The frontend sends the same `session_id` for each turn in a conversation:

```python
config = {
    "configurable": {
        "session_id": "conversation-123"
    }
}
```

`RunnableWithMessageHistory` calls the history repository using this ID. A different ID creates a separate conversation. The demo uses in-memory history, so it is cleared when the backend process restarts.

### 4. trim_messages

`MessageTrimmer` uses `trim_messages` with `strategy="last"` and `count_tokens_approximately`. It retains the newest prior messages under `MAX_HISTORY_TOKENS`. This is an approximate budget for **history only**. The system prompt, retrieved chunks, and current question also consume the model's context window.

### 5. LangSmith tracing

When `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are configured, LangChain sends traces to the selected LangSmith project. Traces can include model inputs, retrieved website text, outputs, latency and token usage. Do not trace sensitive or confidential data unless your policies permit it.

### 6. LangServe and external applications

`add_routes()` exposes the runnable under `/rag_chat`, including `/invoke`, `/batch` and `/stream`. Another backend or application can call `/rag_chat/invoke` using HTTP.

Example request:

```json
{
  "input": {
    "question": "What is this website about?"
  },
  "config": {
    "configurable": {
      "session_id": "external-client-session"
    }
  }
}
```

Example using Python `requests`:

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/rag_chat/invoke",
    json={
        "input": {"question": "Summarize the website"},
        "config": {"configurable": {"session_id": "my-external-session"}},
    },
    timeout=120,
)
response.raise_for_status()
print(response.json()["output"]["answer"])
```

## Troubleshooting

- **Groq authentication error:** Check `GROQ_API_KEY` in `.env`; restart the backend after editing it.
- **Model unavailable:** Change `GROQ_MODEL` to a model currently enabled for your Groq account.
- **Embedding model download fails:** Check internet access and Hugging Face model access; retry after resolving the network issue.
- **No website indexed:** Call `/api/ingest` or use the Streamlit **Index website** control before chatting.
- **No website text extracted:** Try a public HTML page. Some sites block scraping or rely on client-side JavaScript.
- **Conversation history disappears:** The sample uses in-memory history. A restart clears it by design.
- **LangSmith is empty:** Verify the API key, tracing flag, project name and endpoint in `.env`.

## Useful official references

- [ChatGroq integration](https://reference.langchain.com/python/langchain-groq/chat_models/ChatGroq)
- [Groq + LangChain guide](https://console.groq.com/docs/langchain)
- [WebBaseLoader guide](https://python.langchain.com/docs/integrations/document_loaders/web_base/)
- [LangChain message history](https://python.langchain.com/docs/expression_language/how_to/message_history/)
- [Message trimming](https://python.langchain.com/docs/how_to/trim_messages/)
- [LangSmith tracing](https://docs.smith.langchain.com/)
- [LangServe repository and deprecation notice](https://github.com/langchain-ai/langserve)
