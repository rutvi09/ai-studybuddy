import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from studybuddy.chat import create_initial_history


st.set_page_config(
    page_title="StudyBuddy",
    page_icon=":books:",
    layout="wide",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: "Inter", "Segoe UI", sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #07111f 0%, #0d1628 55%, #11182d 100%);
        color: #f7f8ff;
    }
    [data-testid="stSidebar"] {
        background: rgba(10, 18, 38, 0.96);
        border-right: 1px solid rgba(139, 92, 246, 0.22);
    }
    [data-testid="stChatMessage"] {
        background: rgba(18, 29, 54, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 18px;
        padding: 0.35rem 0.8rem;
        margin-bottom: 0.45rem;
    }
    .brand-mark {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f7f8ff;
    }
    .brand-mark span {
        color: #8b5cf6;
    }
    .subtitle {
        color: #aab6d3;
        margin-top: -0.35rem;
        margin-bottom: 1.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = create_initial_history()
    if "display_messages" not in st.session_state:
        st.session_state.display_messages = []
    if "generated_flashcards" not in st.session_state:
        st.session_state.generated_flashcards = []


def add_langchain_exchange(user_text: str, assistant_text: str) -> None:
    st.session_state.chat_history.append(HumanMessage(content=user_text))
    st.session_state.chat_history.append(AIMessage(content=assistant_text))


def clear_chat() -> None:
    st.session_state.chat_history = create_initial_history()
    st.session_state.display_messages = []
    st.session_state.generated_flashcards = []
    st.rerun()


initialize_session_state()

with st.sidebar:
    st.markdown(
        '<div class="brand-mark">Study<span>Buddy</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Your personal AI study companion")
    st.divider()

    topic = st.text_input("Study topic", placeholder="e.g. Python functions")
    explain_clicked = st.button("Explain topic", use_container_width=True)
    flashcards_clicked = st.button("Generate flashcards", use_container_width=True)
    clear_clicked = st.button("Clear chat", use_container_width=True)

    st.divider()
    st.caption(
        "Chat with StudyBuddy, explain a topic, or turn it into five flashcards."
    )

if clear_clicked:
    clear_chat()

st.markdown(
    """
    # StudyBuddy
    <p class="subtitle">Your personal AI study companion</p>
    """,
    unsafe_allow_html=True,
)

for message in st.session_state.display_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if explain_clicked:
    if not topic.strip():
        st.warning("Enter a study topic before choosing Explain.")
    else:
        try:
            with st.spinner("Building a beginner-friendly explanation..."):
                from day04.chains import study_chain

                explanation = study_chain.invoke(
                    {"topic": topic.strip(), "level": "beginner"}
                )

            user_text = f"Explain {topic.strip()}."
            st.session_state.display_messages.append(
                {"role": "user", "content": user_text}
            )
            st.session_state.display_messages.append(
                {"role": "assistant", "content": explanation}
            )
            add_langchain_exchange(user_text, explanation)
            st.rerun()
        except Exception as exc:
            st.error(f"I could not generate the explanation. {exc}")

if flashcards_clicked:
    if not topic.strip():
        st.warning("Enter a study topic before choosing Flashcards.")
    else:
        try:
            with st.spinner("Generating five flashcards..."):
                from studybuddy.chains import make_flashcards

                flashcard_set = make_flashcards(topic.strip())

            if not getattr(flashcard_set, "cards", None):
                st.warning("No flashcards were returned. Please try again.")
            else:
                user_text = f"Create flashcards for {topic.strip()}."
                st.session_state.display_messages.append(
                    {"role": "user", "content": user_text}
                )
                st.session_state.display_messages.append(
                    {
                        "role": "assistant",
                        "content": f"Here are five flashcards for **{flashcard_set.topic}**.",
                    }
                )
                st.session_state.generated_flashcards = flashcard_set.cards

                card_answers = [
                    f"{index}. {card.answer}"
                    for index, card in enumerate(flashcard_set.cards, start=1)
                ]
                add_langchain_exchange(
                    user_text,
                    "\n".join(
                        [
                            f"Here are five flashcards for {flashcard_set.topic}.",
                            *card_answers,
                        ]
                    ),
                )
        except Exception as exc:
            st.error(f"I could not generate flashcards. {exc}")

if st.session_state.generated_flashcards:
    st.markdown("### Study flashcards")
    for index, card in enumerate(st.session_state.generated_flashcards, start=1):
        with st.expander(
            f"Card {index}: {card.question}",
            expanded=False,
        ):
            st.markdown(card.answer)

user_text = st.chat_input("Ask StudyBuddy anything...")
if user_text:
    st.session_state.display_messages.append(
        {"role": "user", "content": user_text.strip()}
    )
    with st.chat_message("user"):
        st.markdown(user_text.strip())

    try:
        with st.chat_message("assistant"):
            with st.spinner("StudyBuddy is thinking..."):
                from studybuddy.chat import chat

                reply, st.session_state.chat_history = chat(
                    st.session_state.chat_history,
                    user_text,
                )
            st.markdown(reply)

        st.session_state.display_messages.append(
            {"role": "assistant", "content": reply}
        )
    except Exception as exc:
        error_message = (
            "I couldn't reach the AI provider. Check your model/provider "
            f"configuration and try again. Details: {exc}"
        )
        with st.chat_message("assistant"):
            st.error(error_message)
        st.session_state.display_messages.append(
            {"role": "assistant", "content": error_message}
        )
