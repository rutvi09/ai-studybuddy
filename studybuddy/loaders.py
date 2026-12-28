import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


logger = logging.getLogger(__name__)


def load_all(folder: str | Path) -> list[Document]:
    """Load PDF and text files from a folder, skipping files that cannot be read."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        logger.warning(
            "Document folder does not exist or is not a directory: %s",
            folder_path,
        )
        return []

    documents: list[Document] = []
    for file_path in sorted(
        folder_path.iterdir(),
        key=lambda path: path.name.casefold(),
    ):
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()
        if extension not in {".pdf", ".txt"}:
            logger.info("Skipping unsupported document file: %s", file_path)
            continue

        try:
            if extension == ".pdf":
                loader = PyPDFLoader(str(file_path))
            else:
                loader = TextLoader(
                    str(file_path),
                    encoding="utf-8",
                    autodetect_encoding=True,
                )
            loaded_documents = loader.load()
        except Exception:
            logger.exception("Could not load document: %s", file_path)
            continue

        for document in loaded_documents:
            document.metadata.setdefault("source", str(file_path))
            document.metadata["file_name"] = file_path.name
            document.metadata["file_type"] = extension[1:]
            documents.append(document)

    return documents
