"""Keeps recent conversation messages within an approximate token budget."""
from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from backend.config.settings import Settings


class MessageTrimmer:
    """Encapsulates the conversation-history trimming policy."""

    def __init__(self, settings: Settings) -> None:
        self._max_tokens = settings.max_history_tokens

    def trim(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Keep the newest complete messages; do not split a message in half.

        The token count is approximate and applies only to prior chat history.
        Prompt instructions, retrieved website context, and the current question
        take additional space in the model context window.
        """
        if not messages:
            return []

        return trim_messages(
            messages,
            max_tokens=self._max_tokens,
            token_counter=count_tokens_approximately,
            strategy="last",
            allow_partial=False,
            include_system=False,
        )
