from typing import Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from studybuddy.loaders import load_all


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def split_docs(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split documents into overlapping chunks while preserving their metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_index() -> Chroma:
    """Load, split, and persist the StudyBuddy notes in a Chroma collection."""
    documents = load_all("data")
    chunks = split_docs(documents)
    vector_store = Chroma(
        collection_name="studybuddy",
        embedding_function=get_embeddings(),
        persist_directory="./chroma_db",
    )

    if not vector_store.get(limit=1)["ids"] and chunks:
        vector_store.add_documents(chunks)

    return vector_store


def get_retriever(
    k: int = 4,
    search_type: Literal["similarity", "mmr"] = "similarity",
    vector_store: Chroma | None = None,
) -> VectorStoreRetriever:
    """Return a similarity or maximal-marginal-relevance retriever."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if search_type not in {"similarity", "mmr"}:
        raise ValueError("search_type must be 'similarity' or 'mmr'.")

    if vector_store is None:
        vector_store = build_index()
    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )