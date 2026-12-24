"""Factory for the Groq chat model used by the RAG chain."""
from langchain_groq import ChatGroq

from backend.config.settings import Settings


def create_chat_model(settings: Settings) -> ChatGroq:
    """Create a ChatGroq instance from the configured model and API key."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is required to create the chat model.")

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0.1,
        max_retries=2,
    )
