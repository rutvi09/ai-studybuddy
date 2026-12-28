import os
from pathlib import Path
import textwrap
import time

os.environ.setdefault("USER_AGENT", "StudyBuddy-Day08-Demo")

from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from studybuddy.chains import summarise_chain
from studybuddy.llm import get_llm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data"
PDF_PATH = DATA_FOLDER / "day08_study_notes.pdf"
TEXT_PATH = DATA_FOLDER / "day08_notes.txt"
WEB_URL = "https://www.python.org/about/"
MAX_CHUNK_CHARS = 3500


def show_documents(label: str, documents: list[Document]) -> None:
    print(f"\n{label}: {len(documents)} Document(s)")
    if documents:
        first_document = documents[0]
        print("Metadata example:", first_document.metadata)
        print("page_content example:")
        print(first_document.page_content[:500])


def split_text(text: str) -> list[str]:
    """Split long text into readable chunks for the map step."""
    return textwrap.wrap(text, width=MAX_CHUNK_CHARS) or [text]


def map_reduce_summary(documents: list[Document]) -> str:
    """Summarise chunks, then combine their summaries into one overview."""
    document_content = "\n\n".join(document.page_content for document in documents)
    if not document_content.strip():
        raise ValueError("The PDF does not contain any text to summarise.")

    map_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarise this part of a study document in simple language. "
                "Keep its important ideas and do not add outside facts.",
            ),
            ("human", "{document_content}"),
        ]
    )
    reduce_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Combine these notes into one clear, beginner-friendly summary. "
                "Keep the main ideas and remove repetition.",
            ),
            ("human", "{document_summaries}"),
        ]
    )

    llm = get_llm()
    map_chain = map_prompt | llm | StrOutputParser()
    reduce_chain = reduce_prompt | llm | StrOutputParser()
    mapped_summaries = [
        map_chain.invoke({"document_content": chunk})
        for document in documents
        for chunk in split_text(document.page_content)
    ]

    while len(mapped_summaries) > 1:
        combined_summaries = "\n\n".join(mapped_summaries)
        mapped_summaries = [
            reduce_chain.invoke({"document_summaries": chunk})
            for chunk in split_text(combined_summaries)
        ]

    return reduce_chain.invoke({"document_summaries": mapped_summaries[0]})


def main() -> None:
    pdf_documents = PyPDFLoader(str(PDF_PATH)).load()
    show_documents("PDF (PyPDFLoader)", pdf_documents)

    web_documents = WebBaseLoader(
        web_path=WEB_URL,
        requests_kwargs={"headers": {"User-Agent": "StudyBuddy-Day08-Demo"}},
    ).load()
    show_documents("Web page (WebBaseLoader)", web_documents)

    text_documents = TextLoader(str(TEXT_PATH), encoding="utf-8").load()
    show_documents("Text file (TextLoader)", text_documents)

    web_content = "\n\n".join(document.page_content for document in web_documents)
    print("\nStuff summary of the web page:")
    start_time = time.perf_counter()
    print(summarise_chain(web_content))
    print(f"Stuff elapsed time: {time.perf_counter() - start_time:.2f} seconds")

    print("\nMap-reduce summary of the PDF:")
    start_time = time.perf_counter()
    print(map_reduce_summary(pdf_documents))
    print(f"Map-reduce elapsed time: {time.perf_counter() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
