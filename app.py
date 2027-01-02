from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from studybuddy.chat import create_initial_history
from studybuddy.chains import summarise_chain


PROJECT_ROOT = Path(__file__).resolve().parent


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
    if "note_summary" not in st.session_state:
        st.session_state.note_summary = None
    if "note_summary_files" not in st.session_state:
        st.session_state.note_summary_files = []
    if "note_summary_document_count" not in st.session_state:
        st.session_state.note_summary_document_count = 0
    if "note_summary_message" not in st.session_state:
        st.session_state.note_summary_message = None
    if "rag_answer" not in st.session_state:
        st.session_state.rag_answer = None
    if "rag_sources" not in st.session_state:
        st.session_state.rag_sources = []


def add_langchain_exchange(user_text: str, assistant_text: str) -> None:
    st.session_state.chat_history.append(HumanMessage(content=user_text))
    st.session_state.chat_history.append(AIMessage(content=assistant_text))


def clear_chat() -> None:
    st.session_state.chat_history = create_initial_history()
    st.session_state.display_messages = []
    st.session_state.generated_flashcards = []
    st.session_state.rag_answer = None
    st.session_state.rag_sources = []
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
    summarise_clicked = st.button(
        "📄 Summarise My Notes",
        use_container_width=True,
    )
    ask_notes_mode = st.toggle("Ask my notes", value=False)
    clear_clicked = st.button("Clear chat", use_container_width=True)

    st.divider()
    st.caption(
        "Chat with StudyBuddy, explain a topic, or turn it into five flashcards."
    )
    if ask_notes_mode:
        st.caption("RAG mode: answers will use retrieved study documents.")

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

if summarise_clicked:
    st.session_state.note_summary = None
    st.session_state.note_summary_files = []
    st.session_state.note_summary_document_count = 0
    st.session_state.note_summary_message = None

    try:
        from studybuddy.loaders import load_all

        with st.spinner("Loading and summarising your notes..."):
            documents = load_all(PROJECT_ROOT / "data")
            if not documents:
                st.session_state.note_summary_message = (
                    "No PDF or TXT documents were found in the data folder. "
                    "Add a supported file and try again."
                )
            else:
                st.session_state.note_summary_files = sorted(
                    {
                        document.metadata.get("file_name", "Unknown file")
                        for document in documents
                    }
                )
                st.session_state.note_summary_document_count = len(documents)
                combined_content = "\n\n".join(
                    f"Source: {document.metadata.get('file_name', 'Unknown file')}\n"
                    f"{document.page_content}"
                    for document in documents
                )
                st.session_state.note_summary = summarise_chain(combined_content)
    except Exception as exc:
        st.session_state.note_summary_message = (
            f"I could not load or summarise your notes. Details: {exc}"
        )

if st.session_state.note_summary_message:
    st.warning(st.session_state.note_summary_message)

if st.session_state.note_summary:
    st.markdown("### Your notes summary")
    st.caption(
        f"Loaded {st.session_state.note_summary_document_count} document(s) "
        f"from {len(st.session_state.note_summary_files)} file(s)."
    )
    st.markdown(
        "**Files:** " + ", ".join(st.session_state.note_summary_files)
    )
    st.markdown(st.session_state.note_summary)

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
                if ask_notes_mode:
                    from studybuddy.rag import ask_notes

                    result = ask_notes(user_text)
                    reply = result.answer
                    st.session_state.rag_answer = reply
                    st.session_state.rag_sources = result.sources
                    if reply == "I don't know from these notes.":
                        st.session_state.rag_answer = reply
                else:
                    from studybuddy.chat import chat

                    reply, st.session_state.chat_history = chat(
                        st.session_state.chat_history,
                        user_text,
                    )
                    st.session_state.rag_answer = None
                    st.session_state.rag_sources = []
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

if st.session_state.rag_sources:
    with st.expander("View Sources"):
        for index, document in enumerate(st.session_state.rag_sources, start=1):
            from studybuddy.rag import format_source

            st.markdown(f"**Source {index}: {format_source(document)}**")
            st.markdown(document.page_content)
