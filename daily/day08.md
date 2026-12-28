# Day 08 — Document Loaders & Summarisation

## What I Learned

- LangChain Documents keep readable `page_content` separate from descriptive `metadata`.
- `PyPDFLoader` can return a Document for each PDF page; `TextLoader` loads plain text; `WebBaseLoader` reads a web page.
- Stuff summarisation puts the whole short document into one prompt.
- Map-reduce summarisation maps over smaller chunks and reduces their summaries.
- A model's context window limits how much text can fit in a prompt.

## Challenge

The local PDF and text examples are original StudyBuddy learning notes:

- PDF: `data/day08_study_notes.pdf`
- Text file: `data/day08_notes.txt`
- Web page: [About Python](https://www.python.org/about/)

The loader counts, metadata examples, summaries, and timings below are from a
successful run of `python -m daily.day08_loaders`; they are not guessed.

| Source | Loader | Documents returned | Metadata example |
|---|---|---:|---|
| `data/day08_study_notes.pdf` | `PyPDFLoader` | 3 (one per page) | `source` ends in `day08_study_notes.pdf`; `total_pages: 3`, `page: 0`, `page_label: "1"` |
| `https://www.python.org/about/` | `WebBaseLoader` | 1 | `source: "https://www.python.org/about/"`, `title: "About Python™ \| Python.org"`, `language: "en"` |
| `data/day08_notes.txt` | `TextLoader` | 1 | `source` ends in `day08_notes.txt` |

The PDF and text files contain original StudyBuddy examples. The web loader
returned the Python.org About page with a title and description in its metadata.
For each source the demo printed the first Document's `page_content` excerpt as
well as its metadata.

### Stuff Summary of the Web Page

The actual model-generated summary covered these points:

**What Python™ Is**

- A powerful, fast programming language that works on almost any computer
  (Windows, macOS, Linux, Android, iOS, etc.).
- It “plays well with others” — it can be combined with other languages and tools.
- Designed to be friendly and easy for beginners to learn.
- Completely open-source: anyone can use it for free, even in commercial
  projects. The Python Software Foundation (PSF) holds the OSI-approved license.

**Getting Started**

- Beginner's Guides for people who have never programmed and people who know
  another language.
- Downloads, installation instructions, code samples, documentation, FAQs, and
  help resources.
- Conferences and workshops for learning from other Python users.

**What You Can Build with Python**

- Web and internet sites, database applications, desktop GUIs, scientific and
  numeric computing, educational tools, network programs, software, and games.
- The Python Package Index (PyPI) hosts third-party modules that extend these
  capabilities.

**Community & Support**

- A global community organized by the PSF, with news, newsletters, user groups,
  PyCon, workshops, and ways to contribute.
- The PSF promotes and protects Python and supports an international community.
- Downloads, documentation, community pages, and success stories provide ways
  to continue learning.

### Map-Reduce Summary of the PDF

The actual model-generated summary covered these points:

**Beginner-Friendly Summary: Building a Study-Agent**

**What the agent does:** A study agent is a program that reads study material
and answers learner questions. It should use simple language, stay focused, and
avoid unsupported facts.

**How it works — step-by-step workflow**

1. Load a document into LangChain `Document` objects with `page_content` and
   `metadata`.
2. Split long text into chunks that fit the model's context window.
3. Summarise each piece with the map step, then combine summaries with the
   reduce step. Stuff summarisation is an option for short documents.
4. Give the model clear instructions to keep key details and avoid outside
   facts.
5. Return the summary and relevant metadata so the learner can find the source.

The model's practical tips were to include relevant excerpts in prompts, chunk
before exceeding the context window, use metadata to locate source pages, and
check important wording against the original. Its bottom line was: “Load →
chunk → summarize (stuff or map-reduce) → give a clear prompt → return a
citation-rich answer.”

## Stuff vs Map-Reduce

| Aspect | Stuff | Map-reduce |
|---|---|---|
| Completeness | Keeps the whole short input available to one prompt. | Combines chunk summaries; details can be lost between chunks. |
| Speed | 2.33 seconds in the recorded run. | 4.27 seconds in the recorded run. |
| Context window usage | Sends the entire input at once, so it needs a document that fits. | Sends smaller chunks and then the summaries, so it can handle longer inputs. |
| Best use cases | Short documents and web pages. | Long documents that need to be split into manageable pieces. |
| Limitations | Can exceed the model's context window on long input. | Takes multiple model calls and can lose small details while reducing. |

These are timings from one run of each method, including the model response
time. They show what happened in this run only; they do not prove that one
method is generally faster.

The complete run loaded and summarised all three sources. A later repeat hit a
connection reset while Python's `requests` client fetched the public page; the
earlier run completed successfully. Web loading therefore depends on network
access to the selected page.

The map step processes each PDF page and breaks any page longer than 3,500
characters into smaller pieces. Character length is a beginner-friendly
approximation; it is not an exact token count.

## Project Task

- `studybuddy/loaders.py` uses `PyPDFLoader` for PDFs and `TextLoader` for TXT
  files, adds filename/type metadata, and logs individual loading errors while
  continuing with other files.
- `summarise_chain` in `studybuddy/chains.py` uses StudyBuddy's existing
  `get_llm()` configuration and a beginner-friendly prompt.
- The **📄 Summarise My Notes** button loads documents from `data/`, shows the
  loaded filenames and Document count, then displays the summary. Empty folders
  and loading/model errors produce a helpful message.

## Reflection

I learned that a document is more than a block of text: `page_content` holds the
words, while metadata tells me where the words came from. Short content can be
summarised in one prompt, but longer files need smaller pieces so they fit the
model's context window. Map-reduce makes that possible by summarising pieces
first and combining them afterward, although the final summary still needs to
be checked against the source.
