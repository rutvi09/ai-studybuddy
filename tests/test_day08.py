from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studybuddy.chains import summarise_chain
from studybuddy.loaders import load_all


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DocumentLoaderTests(unittest.TestCase):
    def test_load_all_returns_pdf_pages_and_text_with_useful_metadata(self) -> None:
        documents = load_all(PROJECT_ROOT / "data")

        self.assertEqual(len(documents), 4)
        pdf_documents = [
            document
            for document in documents
            if document.metadata["file_type"] == "pdf"
        ]
        text_documents = [
            document
            for document in documents
            if document.metadata["file_type"] == "txt"
        ]
        self.assertTrue(pdf_documents)
        self.assertTrue(text_documents)
        self.assertEqual(pdf_documents[0].metadata["file_name"], "day08_study_notes.pdf")
        self.assertEqual(text_documents[0].metadata["file_name"], "day08_notes.txt")
        self.assertTrue(pdf_documents[0].page_content.strip())
        self.assertTrue(text_documents[0].page_content.strip())

    def test_missing_folder_and_unsupported_files_return_no_documents(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            folder = Path(temporary_directory)
            (folder / "notes.csv").write_text("not a supported document", encoding="utf-8")

            with self.assertLogs("studybuddy.loaders", level="WARNING") as logged:
                self.assertEqual(load_all(folder), [])
                self.assertEqual(load_all(folder / "missing"), [])

        self.assertIn("does not exist", logged.output[-1])

    def test_a_failed_document_does_not_prevent_other_files_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            folder = Path(temporary_directory)
            (folder / "broken.pdf").touch()
            (folder / "good.txt").write_text("A useful note.", encoding="utf-8")
            pdf_loader = Mock()
            pdf_loader.load.side_effect = OSError("Unreadable PDF")

            with self.assertLogs("studybuddy.loaders", level="ERROR") as logged:
                with patch("studybuddy.loaders.PyPDFLoader", return_value=pdf_loader):
                    documents = load_all(folder)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].page_content, "A useful note.")
        self.assertEqual(documents[0].metadata["file_name"], "good.txt")
        self.assertIn("Could not load document", logged.output[0])


class SummarisationChainTests(unittest.TestCase):
    def test_summarise_chain_uses_the_configured_llm_and_returns_text(self) -> None:
        llm = RunnableLambda(
            lambda _: AIMessage(content="A short, beginner-friendly summary.")
        )

        with patch("studybuddy.chains.get_llm", return_value=llm) as get_llm:
            summary = summarise_chain("A note about active recall.")

        self.assertEqual(summary, "A short, beginner-friendly summary.")
        get_llm.assert_called_once_with()

    def test_summarise_chain_rejects_empty_document_content(self) -> None:
        with patch("studybuddy.chains.get_llm") as get_llm:
            with self.assertRaises(ValueError):
                summarise_chain("  \n ")

        get_llm.assert_not_called()


class StreamlitSummaryButtonTests(unittest.TestCase):
    def test_button_loads_and_displays_note_summary(self) -> None:
        from streamlit.testing.v1 import AppTest

        documents = [
            Document(
                page_content="A note for the learner.",
                metadata={"file_name": "notes.txt", "file_type": "txt"},
            )
        ]
        with (
            patch("studybuddy.loaders.load_all", return_value=documents),
            patch(
                "studybuddy.chains.summarise_chain",
                return_value="A beginner-friendly summary.",
            ),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
            summarise_button = next(
                button
                for button in app.button
                if button.label == "📄 Summarise My Notes"
            )
            summarise_button.click().run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("A beginner-friendly summary." in item.value for item in app.markdown)
        )
        self.assertTrue(any("notes.txt" in item.value for item in app.markdown))

    def test_button_shows_a_helpful_message_when_data_is_empty(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch("studybuddy.loaders.load_all", return_value=[]):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
            summarise_button = next(
                button
                for button in app.button
                if button.label == "📄 Summarise My Notes"
            )
            summarise_button.click().run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("No PDF or TXT documents" in item.value for item in app.warning)
        )


if __name__ == "__main__":
    unittest.main()
