"""Prompt template used by the website conversational RAG chain."""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_rag_prompt() -> ChatPromptTemplate:
    """Create the prompt separately so prompt wording can evolve independently."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a careful assistant that answers questions about a loaded website.
Use the retrieved website context as the primary source of truth.
If the context does not contain the answer, clearly say that you could not find it
on the loaded website. Do not make up website facts.
Use conversation history to understand follow-up questions.
When useful, mention the source URL shown with the retrieved passages.

Retrieved website context:
{context}""",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )
