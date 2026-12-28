from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from studybuddy.llm import get_llm
from studybuddy.schemas import FlashcardSet, QuizSet


summarise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a friendly study tutor. Summarise the supplied notes in simple, "
            "beginner-friendly language. Keep the important ideas, avoid adding facts "
            "that are not in the notes, and use short paragraphs or bullets.",
        ),
        ("human", "Summarise these notes:\n\n{document_content}"),
    ]
)


def summarise_chain(document_content: str) -> str:
    """Summarise document text with the language model configured for StudyBuddy."""
    if not document_content.strip():
        raise ValueError("Document content must not be empty.")

    chain = summarise_prompt | get_llm() | StrOutputParser()
    return chain.invoke({"document_content": document_content.strip()})


def make_flashcards(topic: str) -> FlashcardSet:
    """Generate five beginner-friendly flashcards for a topic."""
    if not topic.strip():
        raise ValueError("Topic must not be empty.")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful study tutor. Create exactly five beginner-friendly "
                "flashcards about the learner's topic. Keep questions and answers clear "
                "and concise.",
            ),
            ("human", "Create flashcards for this topic: {topic}"),
        ]
    )
    structured_llm = get_llm().with_structured_output(FlashcardSet)
    result = (prompt | structured_llm).invoke({"topic": topic.strip()})
    return FlashcardSet.model_validate(result)


def make_quiz(topic: str) -> QuizSet:
    """Generate three multiple-choice questions for a topic."""
    if not topic.strip():
        raise ValueError("Topic must not be empty.")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful study tutor. Create exactly three beginner-friendly "
                "multiple-choice questions about the learner's topic. Each question "
                "must have exactly four distinct options and exactly one correct answer. "
                "Set correct_index to the zero-based index of the correct option "
                "(0 through 3), and explain why it is correct.",
            ),
            ("human", "Create a quiz for this topic: {topic}"),
        ]
    )
    structured_llm = get_llm().with_structured_output(QuizSet)
    result = (prompt | structured_llm).invoke({"topic": topic.strip()})
    return QuizSet.model_validate(result)
