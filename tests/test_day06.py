import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from studybuddy.chat import (
    MAX_CONVERSATION_MESSAGES,
    STUDYBUDDY_PERSONA,
    chat,
    create_initial_history,
    trim_history,
)


class ChatHistoryTests(unittest.TestCase):
    def test_chat_appends_user_and_ai_messages_and_returns_both_values(self) -> None:
        history = create_initial_history()
        sent_messages = []
        llm = Mock()

        def respond(messages):
            sent_messages.extend(messages.copy())
            return AIMessage(content="Let's review the key idea.")

        llm.invoke.side_effect = respond

        with patch("studybuddy.chat.get_llm", return_value=llm):
            reply, updated_history = chat(history, "Explain photosynthesis.")

        self.assertEqual(reply, "Let's review the key idea.")
        self.assertIs(updated_history, history)
        self.assertIsInstance(sent_messages[0], SystemMessage)
        self.assertEqual(sent_messages[0].content, STUDYBUDDY_PERSONA)
        self.assertEqual(sent_messages[1], HumanMessage(content="Explain photosynthesis."))
        self.assertEqual(len(sent_messages), 2)
        self.assertEqual(history, sent_messages + [AIMessage(content=reply)])

    def test_chat_adds_persona_when_history_has_no_system_message(self) -> None:
        history = []
        llm = Mock()
        llm.invoke.return_value = AIMessage(content="Hello!")

        with patch("studybuddy.chat.get_llm", return_value=llm):
            chat(history, "Hi.")

        self.assertIsInstance(history[0], SystemMessage)
        self.assertEqual(history[0].content, STUDYBUDDY_PERSONA)

    def test_trim_keeps_persona_and_last_four_messages_in_order(self) -> None:
        history = create_initial_history()
        for turn in range(3):
            history.extend(
                [
                    HumanMessage(content=f"Question {turn}"),
                    AIMessage(content=f"Answer {turn}"),
                ]
            )

        trimmed_history = trim_history(history)

        self.assertIsInstance(trimmed_history[0], SystemMessage)
        self.assertEqual(trimmed_history[0].content, STUDYBUDDY_PERSONA)
        self.assertEqual(
            trimmed_history[1:],
            history[-MAX_CONVERSATION_MESSAGES:],
        )
        self.assertEqual(len(trimmed_history) - 1, MAX_CONVERSATION_MESSAGES)
        self.assertNotIn(HumanMessage(content="Question 0"), trimmed_history)
        self.assertNotIn(AIMessage(content="Answer 0"), trimmed_history)

    def test_trim_adds_persona_when_history_has_no_system_message(self) -> None:
        trimmed_history = trim_history(
            [HumanMessage(content="Earlier question"), AIMessage(content="Answer")]
        )

        self.assertIsInstance(trimmed_history[0], SystemMessage)
        self.assertEqual(trimmed_history[0].content, STUDYBUDDY_PERSONA)


if __name__ == "__main__":
    unittest.main()
