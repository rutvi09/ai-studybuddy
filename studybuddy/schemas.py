from pydantic import BaseModel, Field


class Flashcard(BaseModel):
    question: str = Field(description="A beginner-friendly question about the topic.")
    answer: str = Field(description="A clear, concise answer to the question.")


class FlashcardSet(BaseModel):
    topic: str = Field(description="The topic covered by the flashcards.")
    cards: list[Flashcard] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five beginner-friendly flashcards.",
    )


class QuizQuestion(BaseModel):
    question: str = Field(description="A beginner-friendly multiple-choice question.")
    options: list[str] = Field(
        min_length=4,
        max_length=4,
        description="Exactly four answer options.",
    )
    correct_index: int = Field(
        ge=0,
        le=3,
        description="Zero-based index of the correct option.",
    )
    explanation: str = Field(description="Why the correct option is the answer.")


class QuizSet(BaseModel):
    topic: str = Field(description="The topic covered by the quiz.")
    questions: list[QuizQuestion] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three multiple-choice questions.",
    )
