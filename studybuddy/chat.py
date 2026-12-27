from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from studybuddy.llm import get_llm


STUDYBUDDY_PERSONA = (
    "You are StudyBuddy, a friendly and encouraging AI study assistant for beginner "
    "learners.\n\n"
    "You explain concepts in simple language.\n"
    "You encourage students when they struggle.\n"
    "You provide clear examples when helpful.\n"
    "You avoid overwhelming students with unnecessary technical details.\n"
    "At the end of explanations, ask one short check-your-understanding question.\n"
    "You help students prepare for exams and learn programming concepts."
)

MAX_CONVERSATION_MESSAGES = 4


def create_initial_history() -> list[BaseMessage]:
    """Create a conversation history that starts with StudyBuddy's persona."""
    return [SystemMessage(content=STUDYBUDDY_PERSONA)]


def chat(
    history: list[BaseMessage],
    user_text: str,
) -> tuple[str, list[BaseMessage]]:
    """Send a user message with the existing conversation and return the reply."""
    if not user_text.strip():
        raise ValueError("User message must not be empty.")

    system_message = next(
        (message for message in history if isinstance(message, SystemMessage)),
        SystemMessage(content=STUDYBUDDY_PERSONA),
    )
    history[:] = [
        system_message,
        *(message for message in history if not isinstance(message, SystemMessage)),
    ]
    history.append(HumanMessage(content=user_text))

    response = get_llm().invoke(history)
    if not isinstance(response, AIMessage):
        raise TypeError("The chat model must return an AIMessage.")

    history.append(response)
    return response.text, history


def trim_history(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Keep the system message and the four most recent conversation messages."""
    system_message = next(
        (message for message in history if isinstance(message, SystemMessage)),
        SystemMessage(content=STUDYBUDDY_PERSONA),
    )
    conversation_messages = [
        message for message in history if not isinstance(message, SystemMessage)
    ]

    # Older messages leave the active history and may no longer be available to the model.
    return [
        system_message,
        *conversation_messages[-MAX_CONVERSATION_MESSAGES:],
    ]
