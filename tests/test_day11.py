import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studybuddy.rag import (
    UNKNOWN_ANSWER,
    ask_notes,
    build_rag_chain,
    format_documents,
    format_source,
)


class RagFormattingTests(unittest.TestCase):
    def test_format_source_uses_pdf_page_label(self) -> None:
        document = Document(
            page_content="A study agent organizes learning material.",
            metadata={
                "file_name": "day08_study_notes.pdf",
                "page": 0,
                "page_label": "1",
            },
        )
        self.assertEqual(
            format_source(document),
            "day08_study_notes.pdf; page: 1",
        )

    def test_format_source_handles_missing_page_metadata(self) -> None:
        document = Document(
            page_content="Active recall is useful.",
            metadata={"file_name": "day08_notes.txt"},
        )
        self.assertEqual(
            format_source(document),
            "day08_notes.txt; page: not provided",
        )

    def test_format_documents_keeps_real_document_content_and_source(self) -> None:
        document = Document(
            page_content="A workflow has a set of steps chosen in advance.",
            metadata={"file_name": "day08_study_notes.pdf", "page_label": "1"},
        )
        formatted = format_documents([document])
        self.assertIn("day08_study_notes.pdf; page: 1", formatted)
        self.assertIn("A workflow has a set of steps chosen in advance.", formatted)


class RagChainTests(unittest.TestCase):
    def test_build_rag_chain_supplies_context_and_question(self) -> None:
        document = Document(
            page_content="A document loader turns PDF and TXT files into Documents.",
            metadata={"file_name": "day08_study_notes.pdf", "page_label": "2"},
        )
        llm = RunnableLambda(lambda _: AIMessage(content="Document loaders create Documents.\nSource: day08_study_notes.pdf; page: 2"))
        retriever = RunnableLambda(lambda _: [document])
        chain = build_rag_chain(retriever=retriever, llm=llm)

        answer = chain.invoke({"question": "What does a document loader do?"})

        self.assertIn("Document loaders create Documents.", answer)
        self.assertIn("day08_study_notes.pdf", answer)

    def test_ask_notes_returns_exact_unknown_answer_without_retrieved_documents(
        self,
    ) -> None:
        with patch("studybuddy.rag.retrieve_documents", return_value=[]):
            result = ask_notes("How do quantum black holes affect this course?")

        self.assertEqual(result.answer, UNKNOWN_ANSWER)
        self.assertEqual(result.sources, [])

    def test_ask_notes_returns_retrieved_documents_as_sources(self) -> None:
        document = Document(
            page_content="Stuff summarization sends a short document to one prompt.",
            metadata={"file_name": "day08_study_notes.pdf", "page_label": "3"},
        )
        llm = RunnableLambda(
            lambda _: AIMessage(
                content="A short document is sent to one prompt. "
                "Source: day08_study_notes.pdf; page: 3"
            )
        )

        with (
            patch("studybuddy.rag.retrieve_documents", return_value=[document]),
            patch(
                "studybuddy.rag.rag_chain",
                build_rag_chain(
                    retriever=RunnableLambda(lambda _: [document]),
                    llm=llm,
                ),
            ),
        ):
            result = ask_notes("What is stuff summarization?")

        self.assertIn("short document", result.answer)
        self.assertEqual(result.sources, [document])


class StreamlitRagModeTests(unittest.TestCase):
    def test_ask_my_notes_toggle_renders_and_returns_sources(self) -> None:
        from streamlit.testing.v1 import AppTest
        from pathlib import Path

        document = Document(
            page_content="A study agent can organize information for a learner.",
            metadata={
                "file_name": "day08_study_notes.pdf",
                "page_label": "1",
            },
        )
        project_root = Path(__file__).resolve().parents[1]

        with patch(
            "studybuddy.rag.ask_notes",
            return_value=type(
                "Result",
                (),
                {
                    "answer": "It organizes learning information.",
                    "sources": [document],
                },
            )(),
        ):
            app = AppTest.from_file(str(project_root / "app.py")).run()
            toggle = next(toggle for toggle in app.toggle if toggle.label == "Ask my notes")
            toggle.set_value(True).run()
            chat_input = app.chat_input[0]
            chat_input.set_value("What can a study agent do?").run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("It organizes learning information." in item.value for item in app.markdown)
        )
        expander = next(
            expander
            for expander in app.expander
            if expander.label == "View Sources"
        )
        self.assertTrue(
            any("day08_study_notes.pdf" in item.value for item in expander.markdown)
        )


if __name__ == "__main__":
    unittest.main()
