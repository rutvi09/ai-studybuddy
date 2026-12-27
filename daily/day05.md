# Day 05 - Structured Output: Flashcards and Quizzes

## What I Learned

Structured output helps an AI return information in a predictable format. Instead of
getting a block of text, an application can work with fields such as questions,
answers, options, and explanations.

## Pydantic Models

I used Pydantic `BaseModel` classes to describe flashcards and quiz questions.
`Field` adds validation rules, such as requiring exactly five flashcards, exactly
three quiz questions, and exactly four options for each question.

The quiz model also checks that `correct_index` is between 0 and 3. The index starts
at zero, so the first answer has index 0 and the fourth answer has index 3.

## Flashcard and Quiz Generation

The flashcard and quiz chains use the configured StudyBuddy language model with
LangChain's `with_structured_output`. Flashcards have a question and answer. Each
multiple-choice question has four options, a correct option, and an explanation.

## Validation

Pydantic validates the model response before it is returned to the terminal quiz.
Invalid list lengths or a correct-answer index outside the allowed range raise a
validation error instead of being silently accepted.

## Challenge Summary

The terminal quiz asks for a topic, displays five generated flashcards, and then
asks three multiple-choice questions. It checks answers from 1 to 4, reports
invalid input, and displays the score, percentage, correct answers, and explanations.
