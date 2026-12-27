from langchain_core.messages import HumanMessage, SystemMessage

from studybuddy.chat import chat, create_initial_history, trim_history


EXIT_COMMANDS = {"quit", "exit"}
MEMORY_COMMANDS = {"memory", "test memory"}
MEMORY_QUESTION = "What do you remember about my name and exam date?"


def main() -> None:
    print("Welcome to StudyBuddy. Type 'exit' or 'quit' to finish.")

    name = input("What is your name? ").strip()
    if name.lower() in EXIT_COMMANDS:
        print("Goodbye!")
        return

    exam_date = input("When is your exam? ").strip()
    if exam_date.lower() in EXIT_COMMANDS:
        print("Goodbye!")
        return
    if not name or not exam_date:
        print("Please enter both your name and your exam date.")
        return

    history = create_initial_history()
    for detail in (f"My name is {name}.", f"My exam date is {exam_date}."):
        reply, history = chat(history, detail)
        print(f"\nStudyBuddy: {reply}")

    print(
        "\nChat normally for a few turns. Type 'memory' to compare what StudyBuddy "
        "recalls before and after trimming the conversation."
    )
    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() in EXIT_COMMANDS:
            print("Goodbye!")
            return
        if not user_text:
            print("Please enter a message.")
            continue

        if user_text.lower() in MEMORY_COMMANDS:
            conversation_turns = sum(
                isinstance(message, HumanMessage) for message in history
            )
            if conversation_turns < 3:
                print("Chat for at least one more turn before testing memory.")
                continue

            before_test_history = history.copy()
            before_reply, _ = chat(before_test_history, MEMORY_QUESTION)
            print(f"\nBefore trimming, StudyBuddy remembers:\n{before_reply}")

            conversation_count = sum(
                not isinstance(message, SystemMessage) for message in history
            )
            history = trim_history(history)
            removed_count = conversation_count - sum(
                not isinstance(message, SystemMessage) for message in history
            )
            print(
                f"\nTrimmed {removed_count} older conversation message(s). "
                "Details found only in removed messages may no longer be available "
                "to StudyBuddy."
            )

            after_reply, history = chat(history, MEMORY_QUESTION)
            print(f"\nAfter trimming, StudyBuddy remembers:\n{after_reply}")
            print("\nMemory comparison:")
            print(f"Before trimming: {before_reply}")
            print(f"After trimming:  {after_reply}")
            if before_reply.strip() == after_reply.strip():
                print("The two replies match. Compare their details with your notes.")
            else:
                print(
                    "The replies differ. StudyBuddy may be starting to forget "
                    "information from older messages."
                )

            history = trim_history(history)
            continue

        reply, history = chat(history, user_text)
        print(f"\nStudyBuddy: {reply}")


if __name__ == "__main__":
    main()
