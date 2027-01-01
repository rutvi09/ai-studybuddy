from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from studybuddy.kb import build_index, get_retriever


QUESTIONS = (
    (
        "AI study agent",
        "How can an AI study agent organize learning information and prepare a focused response?",
    ),
    (
        "Machine learning and deep learning corpus check",
        "What do these StudyBuddy notes explain about machine learning and deep learning?",
    ),
    (
        "Language models",
        "What should a language model do to answer a student's question without adding unsupported facts?",
    ),
    (
        "StudyBuddy document sources",
        "How do the StudyBuddy notes describe a PDF loader's page content and source metadata?",
    ),
    (
        "Long study documents",
        "How can a study assistant handle a long document that does not fit in one model context window?",
    ),
)
K_VALUES = (2, 6)
SEARCH_TYPES = ("similarity", "mmr")


def format_source(document: Document) -> str:
    """Format source metadata without assuming a page number is present."""
    metadata: dict[str, Any] = document.metadata
    filename = metadata.get("file_name") or metadata.get("source") or "unknown"
    page = metadata.get("page")
    page_text = str(page) if page is not None else "not provided"
    return f"source={Path(str(filename)).name}; page (metadata value)={page_text}"


def print_results() -> None:
    """Run the same questions across the requested retrieval configurations."""
    vector_store = build_index()
    for label, question in QUESTIONS:
        print(f"\n{'=' * 80}\n{label}: {question}")
        for search_type in SEARCH_TYPES:
            for k in K_VALUES:
                retriever = get_retriever(
                    k=k,
                    search_type=search_type,
                    vector_store=vector_store,
                )
                documents = retriever.invoke(question)
                print(f"\n--- {search_type.upper()} search, k={k} ---")
                if not documents:
                    print("No documents were retrieved.")
                    continue
                for number, document in enumerate(documents, start=1):
                    print(f"\nResult {number} ({format_source(document)})")
                    print(document.page_content)


def main() -> None:
    print(
        "Day 10: Vector Stores and Retrievers\n"
        "The existing notes do not mention machine learning or deep learning; "
        "that question checks for a corpus gap."
    )
    print_results()


if __name__ == "__main__":
    main()
