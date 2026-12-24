"""Retrieves relevant website chunks and formats them for the RAG prompt."""
from backend.vectorstores.chroma_store import ChromaStoreService


class WebsiteRetrievalService:
    """Hides vector-store details from the chain-building module."""

    def __init__(self, vector_store: ChromaStoreService) -> None:
        self._vector_store = vector_store

    def get_context(self, question: str) -> str:
        """Return top matching chunks with source metadata for the prompt."""
        retriever = self._vector_store.get_retriever()
        documents = retriever.invoke(question)

        if not documents:
            return "No relevant website passages were found for this question."

        context_parts = []
        for index, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "Unknown source")
            context_parts.append(
                f"[Passage {index} | Source: {source}]\n{document.page_content}"
            )
        return "\n\n".join(context_parts)
