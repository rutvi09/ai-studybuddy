from studybuddy.chains import make_flashcards, make_quiz


def main() -> None:
    topic = input("Enter a topic to study: ").strip()
    if not topic:
        print("Please enter a topic.")
        return

    flashcards = make_flashcards(topic)
    print(f"\nFlashcards: {flashcards.topic}")
    for number, card in enumerate(flashcards.cards, start=1):
        print(f"\n{number}. {card.question}")
        print(f"   Answer: {card.answer}")

    quiz = make_quiz(topic)
    print(f"\nQuiz: {quiz.topic}")
    score = 0

    for number, question in enumerate(quiz.questions, start=1):
        print(f"\n{number}. {question.question}")
        for option_number, option in enumerate(question.options, start=1):
            print(f"   {option_number}. {option}")

        while True:
            answer = input("Your answer (1-4): ").strip()
            if answer in {"1", "2", "3", "4"}:
                selected_index = int(answer) - 1
                break
            print("Invalid input. Please enter a number from 1 to 4.")

        if selected_index == question.correct_index:
            score += 1
            print("Correct!")
        else:
            print("Not quite.")

        correct_answer = question.options[question.correct_index]
        print(f"Correct answer: {correct_answer}")
        print(f"Explanation: {question.explanation}")

    percentage = score / len(quiz.questions) * 100
    print(f"\nFinal score: {score}/{len(quiz.questions)} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()
