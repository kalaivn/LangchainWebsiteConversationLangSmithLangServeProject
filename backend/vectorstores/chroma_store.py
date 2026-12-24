"""Owns the lifecycle of the persistent Chroma vector store."""
from pathlib import Path
from threading import RLock
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.config.settings import Settings


class WebsiteNotIndexedError(RuntimeError):
    """Raised when chat is requested before a website is indexed."""


class ChromaStoreService:
    """Creates, reloads and replaces the single active website collection."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._vector_store: Chroma | None = None
        self._lock = RLock()
        self._settings.chroma_persist_directory.mkdir(parents=True, exist_ok=True)
        self._load_existing_collection()

    def _new_store(self) -> Chroma:
        """Open the configured persistent collection (creating it if missing)."""
        return Chroma(
            collection_name=self._settings.chroma_collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(self._settings.chroma_persist_directory),
        )

    def _load_existing_collection(self) -> None:
        """Reconnect to Chroma after a backend restart, if vectors already exist."""
        database_file = self._settings.chroma_persist_directory / "chroma.sqlite3"
        if not database_file.exists():
            return

        with self._lock:
            candidate = self._new_store()
            # Chroma's collection count tells us whether this collection contains
            # an indexed website rather than only an empty collection shell.
            if candidate._collection.count() > 0:
                self._vector_store = candidate

    def replace_documents(self, documents: Sequence[Document]) -> int:
        """Replace the active website collection with the provided chunks."""
        if not documents:
            raise ValueError("Cannot index an empty document list.")

        with self._lock:
            # This learning app keeps one active website. Delete the old collection
            # before adding the newly selected website's chunks.
            if self._vector_store is not None:
                self._vector_store.delete_collection()
                self._vector_store = None

            self._vector_store = Chroma.from_documents(
                documents=list(documents),
                embedding=self._embeddings,
                collection_name=self._settings.chroma_collection_name,
                persist_directory=str(self._settings.chroma_persist_directory),
            )
            return len(documents)

    def get_retriever(self):
        """Return a retriever over the active website collection."""
        with self._lock:
            if self._vector_store is None:
                raise WebsiteNotIndexedError(
                    "No website is indexed. Call the ingestion endpoint first."
                )
            return self._vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": self._settings.retriever_k},
            )
