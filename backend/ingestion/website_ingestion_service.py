"""Website loading, text splitting and handing chunks to the vector store."""
from ipaddress import ip_address
from urllib.parse import urlparse

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config.settings import Settings
from backend.vectorstores.chroma_store import ChromaStoreService


'''
Validates that the URL uses HTTP/HTTPS.
Rejects localhost and private IP addresses.
Uses WebBaseLoader to download the website and extract readable text.
Filters empty documents and adds the source URL to metadata.
Splits the text into chunks using RecursiveCharacterTextSplitter.
Replaces the existing Chroma vector-store documents with these chunks.

'''

class InvalidWebsiteURL(ValueError):
    """Raised when the supplied URL is not a valid public HTTP(S) address."""


class WebsiteIngestionService:
    """Coordinates the ingestion pipeline without exposing loader details to API."""

    def __init__(self, settings: Settings, vector_store: ChromaStoreService) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @staticmethod
    def _validate_public_url(url: str) -> None:
        """Allow public HTTP(S) targets and reject common local/private targets."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise InvalidWebsiteURL("Please provide a valid public HTTP or HTTPS URL.")

        hostname = parsed.hostname.lower()
        if hostname in {"localhost", "localhost.localdomain"}:
            raise InvalidWebsiteURL("Localhost URLs cannot be ingested.")

        # If the hostname itself is an IP address, disallow non-public ranges.
        # For domains, DNS-based private-address resolution is outside this demo.
        try:
            address = ip_address(hostname)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise InvalidWebsiteURL("Private or loopback IP addresses cannot be ingested.")

    def ingest(self, url: str) -> dict:
        """Load one website, split its text, and replace the active Chroma index."""
        self._validate_public_url(url)

        # WebBaseLoader fetches the server-returned HTML and parses readable text.
        # It does not execute JavaScript, so client-rendered-only content may be absent.
        loader = WebBaseLoader(
            web_path=url,
            requests_kwargs={
                "headers": {
                    "User-Agent": "Mozilla/5.0 (compatible; ModularWebsiteRAG/1.0)"
                }
            },
        )
        documents = loader.load()
        readable_documents = [doc for doc in documents if doc.page_content.strip()]
        if not readable_documents:
            raise ValueError("No readable text was extracted from this webpage.")

        # Add a consistent source field; retrieval uses it to label context chunks.
        for document in readable_documents:
            document.metadata["source"] = url

        chunks = self._splitter.split_documents(readable_documents)
        indexed_chunks = self._vector_store.replace_documents(chunks)

        return {
            "message": "Website indexed successfully.",
            "url": url,
            "pages_loaded": len(readable_documents),
            "chunks_created": indexed_chunks,
        }
