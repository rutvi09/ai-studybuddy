# Day 11 — RAG Chatbot with Sources

## What I Learned

RAG means Retrieval-Augmented Generation. It combines document retrieval with
an LLM response so the model answers from supplied study material instead of
only using its earlier training.

### Closed-Book and Open-Book Models

A closed-book answer relies on the model's existing knowledge. An open-book
answer gives the model retrieved context and asks it to use that context. RAG
makes StudyBuddy open-book for the files in `data/`.

### Retrieve, Augment, Generate

1. **Retrieve:** `get_retriever()` searches the persisted Chroma index for relevant chunks.
2. **Augment:** `format_documents()` adds real filename and page metadata to those chunks.
3. **Generate:** `rag_chain` passes the question and formatted context to `get_llm()`.

Source citations matter because a learner can verify an answer against the
original document instead of trusting the generated wording alone.

## How the Retriever and RAG Chain Work

`studybuddy/kb.py` builds or opens the `studybuddy` Chroma collection. The
retriever returns the nearest document chunks with `k=4` by similarity.

`studybuddy/rag.py` formats each chunk with `file_name` and PDF
`page_label`/page metadata, then uses `ChatPromptTemplate`,
runnable mappings, `StrOutputParser`, and the existing `get_llm()` to generate
the answer. It also keeps the exact retrieved `Document` objects separately so
the Streamlit source expander cannot claim a citation that the retriever did not
return.

The prompt requires the model to answer only from the retrieved context. When
the context is insufficient, it must return exactly:

```text
I don't know from these notes.
```

## What I Implemented

- Added reusable RAG functions in `studybuddy/rag.py`.
- Added an **Ask my notes** toggle to the Streamlit interface.
- Added a **View Sources** expander containing actual retrieved text, filename,
  and page metadata.
- Preserved general chat, explanation, flashcard, summarisation, and clear-chat
  behavior.
- Added focused unit and Streamlit tests.
- Updated the README to identify StudyBuddy v0.2.

## Verified Live RAG Results

The following results came from the real embedding, Chroma, retriever, and Groq
configuration in `.venv`. Each answerable question retrieved
`day08_study_notes.pdf`; the TXT file was also returned for some queries, but it
has no page metadata.

### Answerable Questions

| Question | Verified result | Supporting source |
|---|---|---|
| How does a study agent organize a learner's information and prepare a response? | It receives a question, examines learning material, follows a workflow such as loading, dividing, summarising, and combining sections, and prepares a focused response. | `day08_study_notes.pdf`, page 1 |
| What does a document loader return from a PDF or text file? | A loader converts a source into LangChain `Document` objects, commonly with one Document per PDF page. | `day08_study_notes.pdf`, page 2 |
| Why should an application prepare a very long document before sending it to a model? | The model context window limits input size, so an overly long document can exceed the limit and the application should prepare, chunk, or trim it first. | `day08_study_notes.pdf`, page 2 |
| How does stuff summarisation work and when is it useful? | It places all text from a short document in one prompt and is useful when the document fits comfortably in the context window. | `day08_study_notes.pdf`, page 3 |
| What are the map and reduce steps in map-reduce summarisation? | The map step splits and summarises chunks separately; the reduce step combines chunk summaries into an overview, reducing further in groups if needed. | `day08_study_notes.pdf`, page 3 |

### Unanswerable Questions

| Question | Verified result |
|---|---|
| How do quantum black holes affect Python memory management? | `I don't know from these notes.` |
| How do I bake a chocolate cake according to these notes? | `I don't know from these notes.` |

The unanswerable live run also returned document chunks from the existing
collection, but the model followed the context-only prompt and did not invent
an answer.

## Problems Encountered and Solutions

- The project `.venv` initially lacked dependencies. Dependencies were
  installed from `requirements.txt`.
- The Windows console could not encode a generated narrow no-break space during
  the live run. The verification command used `PYTHONIOENCODING=utf-8`.
- Streamlit source display needs to run after the chat action updates session
  state. The source expander is therefore rendered after the chat branch, so the
  retrieved documents appear in the same rerun.
- TXT metadata has no page number. The formatter explicitly reports
  `page: not provided` rather than guessing.

## Key Learnings

Retrieval is only useful if the returned chunks are grounded and the LLM is
constrained to them. Keeping retrieved `Document` objects separate from model
text prevents citations from being fabricated. PDF `page_label` values provide
human-readable page numbers, while TXT sources safely report that page metadata
is unavailable.
