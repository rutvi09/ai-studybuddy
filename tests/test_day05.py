from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from daily import day05_quiz
from studybuddy.chains import make_flashcards, make_quiz
from studybuddy.schemas import FlashcardSet, QuizQuestion, QuizSet


def make_flashcard_set(card_count: int = 5) -> dict[str, object]:
    return {
        "topic": "Photosynthesis",
        "cards": [
            {"question": f"Question {number}?", "answer": f"Answer {number}"}
            for number in range(card_count)
        ],
    }


def make_quiz_set(
    question_count: int = 3,
    option_count: int = 4,
    correct_index: int = 0,
) -> dict[str, object]:
    return {
        "topic": "Photosynthesis",
        "questions": [
            {
                "question": f"Question {number}?",
                "options": [f"Option {option}" for option in range(option_count)],
                "correct_index": correct_index,
                "explanation": "This is the correct answer.",
            }
            for number in range(question_count)
        ],
    }


class StructuredOutputSchemaTests(unittest.TestCase):
    def test_flashcard_set_requires_exactly_five_cards(self) -> None:
        flashcards = FlashcardSet.model_validate(make_flashcard_set())
        self.assertEqual(len(flashcards.cards), 5)

        with self.assertRaises(ValidationError):
            FlashcardSet.model_validate(make_flashcard_set(card_count=4))

    def test_quiz_set_requires_three_questions_with_four_options(self) -> None:
        quiz = QuizSet.model_validate(make_quiz_set())
        self.assertEqual(len(quiz.questions), 3)
        self.assertTrue(all(len(question.options) == 4 for question in quiz.questions))
        self.assertTrue(
            all(0 <= question.correct_index <= 3 for question in quiz.questions)
        )

        with self.assertRaises(ValidationError):
            QuizSet.model_validate(make_quiz_set(question_count=2))
        with self.assertRaises(ValidationError):
            QuizSet.model_validate(make_quiz_set(option_count=3))

    def test_correct_index_accepts_first_and_last_options(self) -> None:
        for correct_index in (0, 3):
            with self.subTest(correct_index=correct_index):
                question = QuizQuestion.model_validate(
                    make_quiz_set(question_count=1, correct_index=correct_index)[
                        "questions"
                    ][0]
                )
                self.assertEqual(question.correct_index, correct_index)

    def test_correct_index_outside_range_fails_validation(self) -> None:
        for correct_index in (-1, 4):
            with self.subTest(correct_index=correct_index):
                with self.assertRaises(ValidationError):
                    QuizSet.model_validate(
                        make_quiz_set(correct_index=correct_index)
                    )

    def test_generation_chains_use_and_validate_structured_output(self) -> None:
        flashcard_llm = Mock()
        flashcard_llm.with_structured_output.return_value = RunnableLambda(
            lambda _: make_flashcard_set()
        )
        with patch("studybuddy.chains.get_llm", return_value=flashcard_llm):
            flashcards = make_flashcards("Photosynthesis")

        self.assertIsInstance(flashcards, FlashcardSet)
        self.assertEqual(len(flashcards.cards), 5)
        flashcard_llm.with_structured_output.assert_called_once_with(FlashcardSet)

        quiz_llm = Mock()
        quiz_llm.with_structured_output.return_value = RunnableLambda(
            lambda _: make_quiz_set()
        )
        with patch("studybuddy.chains.get_llm", return_value=quiz_llm):
            quiz = make_quiz("Photosynthesis")

        self.assertIsInstance(quiz, QuizSet)
        self.assertEqual(len(quiz.questions), 3)
        quiz_llm.with_structured_output.assert_called_once_with(QuizSet)

    def test_terminal_quiz_handles_invalid_input_and_reports_score(self) -> None:
        flashcards = FlashcardSet.model_validate(make_flashcard_set())
        quiz = QuizSet.model_validate(
            make_quiz_set(correct_index=0)
        )
        output = StringIO()

        with (
            patch("daily.day05_quiz.make_flashcards", return_value=flashcards),
            patch("daily.day05_quiz.make_quiz", return_value=quiz),
            patch("builtins.input", side_effect=["Photosynthesis", "invalid", "1", "1", "1"]),
            redirect_stdout(output),
        ):
            day05_quiz.main()

        self.assertIn("Invalid input", output.getvalue())
        self.assertIn("Final score: 3/3 (100.0%)", output.getvalue())
        self.assertIn("Explanation: This is the correct answer.", output.getvalue())


if __name__ == "__main__":
    unittest.main()
