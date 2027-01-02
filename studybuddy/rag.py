from dataclasses import dataclass
from typing import Iterable

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from studybuddy.kb import get_retriever
from studybuddy.llm import get_llm


UNKNOWN_ANSWER = "I don't know from these notes."


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    sources: list[Document]


def format_source(document: Document) -> str:
    """Create a source label without inventing missing metadata."""
    metadata = document.metadata
    filename = metadata.get("file_name") or metadata.get("source") or "unknown"
    filename = str(filename).replace("\\", "/").rsplit("/", 1)[-1]

    page = metadata.get("page_label")
    if page is None and metadata.get("page") is not None:
        page = str(int(metadata["page"]) + 1)

    if page is None:
        return f"{filename}; page: not provided"
    return f"{filename}; page: {page}"


def format_documents(documents: Iterable[Document]) -> str:
    """Format retrieved chunks and their real source metadata for the prompt."""
    formatted = []
    for document in documents:
        formatted.append(
            f"[Source: {format_source(document)}]\n{document.page_content.strip()}"
        )
    return "\n\n".join(formatted)


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are StudyBuddy, a citation-conscious study assistant. "
            "Answer only from the retrieved context. Do not use outside knowledge. "
            "If the context does not contain enough information, respond exactly "
            f'"{UNKNOWN_ANSWER}"\n'
            "For an answer, include the supporting filename and page number in the "
            "answer. Use only the source labels supplied in the context. If a source "
            "says page: not provided, say that exactly and do not invent a page.",
        ),
        (
            "human",
            "Retrieved context:\n{context}\n\nQuestion:\n{question}",
        ),
    ]
)


def retrieve_documents(question: str, k: int = 4) -> list[Document]:
    """Retrieve source documents for a question."""
    if not question.strip():
        raise ValueError("Question must not be empty.")
    return get_retriever(k=k, search_type="similarity").invoke(question)


def build_rag_chain(retriever=None, llm=None):
    """Build a reusable LCEL RAG chain.

    Passing a retriever or chat model is useful for tests and alternative setups.
    When omitted, existing StudyBuddy functions provide them at invocation time.
    """
    def retrieve(input_data):
        documents = input_data.get("documents")
        if documents is None:
            documents = (
                retriever.invoke(input_data["question"])
                if retriever is not None
                else retrieve_documents(input_data["question"])
            )
        return documents

    def context(input_data):
        return format_documents(retrieve(input_data))

    def invoke_llm(prompt_value):
        model = llm if llm is not None else get_llm()
        response = model.invoke(prompt_value)
        if hasattr(response, "text"):
            return response.text
        return str(response)

    return (
        {
            "context": RunnableLambda(context),
            "question": RunnableLambda(lambda input_data: input_data["question"]),
        }
        | RAG_PROMPT
        | RunnableLambda(invoke_llm)
        | StrOutputParser()
    )


rag_chain = build_rag_chain()


def ask_notes(question: str, k: int = 4) -> RagAnswer:
    """Retrieve real documents, answer from them, and return those exact sources."""
    if not question.strip():
        raise ValueError("Question must not be empty.")

    documents = retrieve_documents(question, k=k)
    if not documents:
        return RagAnswer(answer=UNKNOWN_ANSWER, sources=[])

    answer = rag_chain.invoke({"question": question, "documents": documents})
    answer = str(answer).strip()
    if not answer:
        answer = UNKNOWN_ANSWER
    return RagAnswer(answer=answer, sources=documents)
