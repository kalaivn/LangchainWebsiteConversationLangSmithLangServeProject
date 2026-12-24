"""Composition root: creates services and wires their dependencies together."""
from dataclasses import dataclass

from backend.chains.conversational_rag import ConversationalRAGChain
from backend.config.settings import Settings, get_settings
from backend.embeddings.embedding_factory import create_embeddings
from backend.ingestion.website_ingestion_service import WebsiteIngestionService
from backend.llm.model_factory import create_chat_model
from backend.memory.message_trimmer import MessageTrimmer
from backend.memory.session_history import SessionHistoryRepository
from backend.retrieval.website_retriever import WebsiteRetrievalService
from backend.vectorstores.chroma_store import ChromaStoreService


@dataclass
class ApplicationContainer:
    """Holds the long-lived services used by API routes and the RAG chain."""
    settings: Settings
    vector_store: ChromaStoreService
    ingestion_service: WebsiteIngestionService
    rag_chain: object


def create_container(settings: Settings | None = None) -> ApplicationContainer:
    """Instantiate services once and inject dependencies explicitly."""
    settings = settings or get_settings()
    settings.validate()

    embeddings = create_embeddings(settings)
    vector_store = ChromaStoreService(settings, embeddings)
    ingestion_service = WebsiteIngestionService(settings, vector_store)

    # Model and memory are independently constructed and injected into the chain.
    llm = create_chat_model(settings)
    retrieval_service = WebsiteRetrievalService(vector_store)
    history_repository = SessionHistoryRepository()
    message_trimmer = MessageTrimmer(settings)

    rag_chain = ConversationalRAGChain(
        llm=llm,
        retriever_service=retrieval_service,
        history_repository=history_repository,
        message_trimmer=message_trimmer,
    ).build()

    return ApplicationContainer(
        settings=settings,
        vector_store=vector_store,
        ingestion_service=ingestion_service,
        rag_chain=rag_chain,
    )


# One shared dependency graph is created for the backend process.
container = create_container()
