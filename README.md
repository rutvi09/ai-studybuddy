
# AI StudyBuddy

## StudyBuddy v0.2

Day 11 adds retrieval-augmented answers from the project study documents, with
retrieved source filenames and page metadata shown in the Streamlit interface.

AI StudyBuddy is a beginner-friendly learning assistant built for the Indian Data
Club × Codebasics "14 Days of AI Agents" challenge.

## Features

- Conversational AI chat with session history
- RAG answers for study documents with source citations
- Study topic explanations using the existing Day 04 `study_chain`
- Five-card flashcard generation using the existing Day 05 `make_flashcards`
- PDF and text document loading with beginner-friendly note summaries
- Clear chat and loading/error states
- Dark navy, purple, and electric-blue Streamlit interface
- Groq or Ollama provider support through `studybuddy.llm`

## Technologies

- Python
- Streamlit
- LangChain
- Pydantic
- Groq / Ollama
- Python `unittest`

## Project Structure

```text
ai-studybuddy/
├── app.py
├── studybuddy/
│   ├── llm.py
│   ├── chat.py
│   ├── chains.py
│   ├── rag.py
│   ├── kb.py
│   ├── loaders.py
│   └── schemas.py
├── day04/
│   └── chains.py
├── daily/
├── tests/
├── requirements.txt
└── .env.example
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Environment Setup

Copy `.env.example` to `.env`, then configure one provider.

For Groq:

```text
GROQ_API_KEY=your_key
LLM_PROVIDER=groq
GROQ_LARGE_MODEL=openai/gpt-oss-120b
GROQ_SMALL_MODEL=openai/gpt-oss-20b
```

For Ollama:

```text
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
```

## Run the Application

```powershell
streamlit run app.py
```

Open the local URL displayed by Streamlit.

## Using StudyBuddy

- **Chat:** type a question in the chat box.
- **Explain:** enter a topic in the sidebar and select "Explain topic".
- **Flashcards:** enter a topic and select "Generate flashcards".
- **Summarise notes:** add PDF or TXT files to `data/` and select
  "📄 Summarise My Notes".
- **Clear Chat:** remove the current chat and reset the conversation persona.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Run the Day 08 loader and summarisation comparison with a configured model and
an internet connection:

```powershell
python -m daily.day08_loaders
```
