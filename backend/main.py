"""Application entry point: FastAPI routes plus the LangServe runnable route."""
from fastapi import FastAPI
from langserve import add_routes

from backend.api.routes.health import router as health_router
from backend.api.routes.ingestion import router as ingestion_router
from backend.container import container

app = FastAPI(
    title="Modular Website RAG API",
    version="2.0.0",
    description=(
        "Website ingestion and conversational RAG using LangChain, ChatGroq, "
        "LangServe and FastAPI."
    ),
)

# Keep ordinary business endpoints in FastAPI routers.
app.include_router(health_router)
app.include_router(ingestion_router)

# Expose the LangChain runnable to Streamlit and other external applications.
# LangServe creates /invoke, /batch, /stream, schema and playground endpoints.
add_routes(
    app,
    container.rag_chain,
    path="/rag_chat",
    playground_type="default",
)
