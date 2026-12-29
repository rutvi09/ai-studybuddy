import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from studybuddy.kb import EMBEDDING_MODEL_NAME, get_embeddings, split_docs


class DocumentChunkingTests(unittest.TestCase):
    def test_split_docs_preserves_metadata_and_respects_chunk_size(self) -> None:
        document = Document(
            page_content="A sentence. " * 120,
            metadata={"file_name": "notes.txt"},
        )

        chunks = split_docs([document], chunk_size=100, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 100 for chunk in chunks))
        self.assertTrue(
            all(chunk.metadata["file_name"] == "notes.txt" for chunk in chunks)
        )

    def test_split_docs_returns_empty_list_for_empty_input(self) -> None:
        self.assertEqual(split_docs([]), [])

    def test_split_docs_rejects_invalid_chunk_configuration(self) -> None:
        document = Document(page_content="Some study notes.")

        for chunk_size, chunk_overlap in ((0, 0), (10, -1), (10, 10)):
            with self.subTest(chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                with self.assertRaises(ValueError):
                    split_docs(
                        [document],
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )


class EmbeddingConfigurationTests(unittest.TestCase):
    def test_get_embeddings_uses_the_minilm_sentence_transformer(self) -> None:
        with patch("studybuddy.kb.HuggingFaceEmbeddings") as embeddings_class:
            result = get_embeddings()

        self.assertIs(result, embeddings_class.return_value)
        embeddings_class.assert_called_once_with(model_name=EMBEDDING_MODEL_NAME)
        self.assertEqual(EMBEDDING_MODEL_NAME, "sentence-transformers/all-MiniLM-L6-v2")


if __name__ == "__main__":
    unittest.main()
