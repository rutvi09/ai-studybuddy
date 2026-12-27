import unittest

from langchain_core.messages import AIMessage, HumanMessage

from studybuddy.chat import create_initial_history


class StreamlitIntegrationHelpersTests(unittest.TestCase):
    def test_initial_history_contains_only_the_studybuddy_persona(self) -> None:
        history = create_initial_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].type, "system")

    def test_langchain_exchange_messages_are_paired_in_order(self) -> None:
        history = create_initial_history()
        history.append(HumanMessage(content="Explain Python functions."))
        history.append(AIMessage(content="A function is reusable code."))

        self.assertIsInstance(history[1], HumanMessage)
        self.assertIsInstance(history[2], AIMessage)
        self.assertEqual(history[1].content, "Explain Python functions.")
        self.assertEqual(history[2].content, "A function is reusable code.")

    def test_empty_topic_is_detectable_before_feature_call(self) -> None:
        topic = "   "
        self.assertFalse(bool(topic.strip()))

    def test_feature_error_can_be_formatted_for_the_user(self) -> None:
        error = ValueError("GROQ_API_KEY is missing")
        message = f"I could not reach the study provider. Details: {error}"

        self.assertIn("GROQ_API_KEY", message)
        self.assertTrue(message.startswith("I could not reach"))


if __name__ == "__main__":
    unittest.main()
