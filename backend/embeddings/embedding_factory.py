"""Factory for local sentence-transformer embeddings."""
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config.settings import Settings


def create_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """Build embeddings locally; Groq is used for chat, not vector creation.

    The all-MiniLM-L6-v2 model creates 384-dimensional sentence embeddings.
    Normalizing vectors makes cosine similarity retrieval behave consistently.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
