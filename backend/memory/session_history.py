"""Session-scoped in-memory message history repository."""
from threading import RLock

from langchain_core.chat_history import InMemoryChatMessageHistory


class SessionHistoryRepository:
    """Returns one chat history object per LangServe session ID.

    This is intentionally in-memory for a learning project. Backend restarts clear
    this dictionary. A persistent Redis or database implementation can replace it.
    """

    def __init__(self) -> None:
        self._histories: dict[str, InMemoryChatMessageHistory] = {}
        self._lock = RLock()

    def get_history(self, session_id: str) -> InMemoryChatMessageHistory:
        """Get or create the history object associated with a conversation ID."""
        if not session_id or not session_id.strip():
            raise ValueError("A non-empty session_id is required.")

        with self._lock:
            if session_id not in self._histories:
                self._histories[session_id] = InMemoryChatMessageHistory()
            return self._histories[session_id]
