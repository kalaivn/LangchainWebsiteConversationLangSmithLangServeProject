"""Composes the RAG workflow and attaches RunnableWithMessageHistory."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

from backend.memory.message_trimmer import MessageTrimmer
from backend.memory.session_history import SessionHistoryRepository
from backend.prompts.rag_prompt import create_rag_prompt
from backend.retrieval.website_retriever import WebsiteRetrievalService


class ConversationalRAGChain:
    """Builds the runnable from independent model, retrieval and memory services."""

    def __init__(
        self,
        llm,
        retriever_service: WebsiteRetrievalService,
        history_repository: SessionHistoryRepository,
        message_trimmer: MessageTrimmer,
    ) -> None:
        self._llm = llm
        self._retriever_service = retriever_service
        self._history_repository = history_repository
        self._message_trimmer = message_trimmer

    def _retrieve_context(self, inputs: dict) -> str:
        """Resolve website passages for the current user question."""
        return self._retriever_service.get_context(inputs["question"])

    def _trim_history(self, inputs: dict):
        """Trim history injected by RunnableWithMessageHistory before prompting."""
        return self._message_trimmer.trim(inputs.get("chat_history", []))

    def build(self):
        """Return a LangServe-compatible conversational RAG runnable.

        LCEL flow:
          input -> assign trimmed history + retrieved context
                -> prompt -> ChatGroq -> string parser

        RunnableWithMessageHistory appends the user's question and the final answer
        to the history identified by config.configurable.session_id.
        """
        prompt = create_rag_prompt()

        rag_chain = (
            RunnablePassthrough.assign(
                chat_history=RunnableLambda(self._trim_history),
                context=RunnableLambda(self._retrieve_context),
            )
            | RunnablePassthrough.assign(
                answer=prompt | self._llm | StrOutputParser()
            )
        )

        return RunnableWithMessageHistory(
            rag_chain,
            self._history_repository.get_history,
            input_messages_key="question",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
