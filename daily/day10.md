# Day 10 — Vector Stores and Retrievers

## What I Learned

A vector store keeps document chunks together with their embeddings so an
application can search by meaning. Semantic search compares an embedded question
with embedded chunks, rather than requiring the same words to appear in both.

Chroma is the vector-store integration used here. It stores the StudyBuddy
collection under `./chroma_db`; persistence lets a later run reopen the
collection instead of starting from an empty index. `build_index()` adds the
current chunks only when that collection is empty.

A retriever turns a search request into relevant Documents. Similarity search
returns chunks closest to the question embedding. Maximal marginal relevance
(MMR) considers relevance while also preferring variety among the returned
chunks. The experiment compares both strategies with `k=2` and `k=6`.

## Questions Used

These are the five questions in `daily/day10_vectorstores.py`:

1. **AI study agent:** How can an AI study agent organize learning information
   and prepare a focused response?
2. **Machine learning and deep learning corpus check:** What do these StudyBuddy
   notes explain about machine learning and deep learning?
3. **Language models:** What should a language model do to answer a student's
   question without adding unsupported facts?
4. **StudyBuddy document sources:** How do the StudyBuddy notes describe a PDF
   loader's page content and source metadata?
5. **Long study documents:** How can a study assistant handle a long document
   that does not fit in one model context window?

The current `data/` files are `day08_notes.txt` and `day08_study_notes.pdf`.
The PDF covers study-agent workflows, language models, document metadata,
context windows, and summarisation. The text file covers active recall, spaced
practice, breaking topics into smaller ideas, and breaks. Neither source
mentions machine learning or deep learning; question 2 deliberately checks
whether the retriever exposes that corpus gap rather than assuming an answer.

## Experiment Results

Run the experiment and replace the placeholders below with its actual output.
The loader's PDF page metadata is zero-based; the script prints the metadata
value as returned. Text documents may have no page metadata.

### Retrieved Chunks

For each question, copy the chunks and their source/page metadata printed by the
script. Do not fill in expected results before running it.

| Question | Similarity, k=2: chunks / source / page | Similarity, k=6: chunks / source / page | MMR, k=2: chunks / source / page | MMR, k=6: chunks / source / page |
|---|---|---|---|---|
| AI study agent | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ |
| Machine learning and deep learning corpus check | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ |
| Language models | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ |
| StudyBuddy document sources | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ |
| Long study documents | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ | _Fill in from run_ |

### Configuration Comparison

| Configuration | What to compare after the run |
|---|---|
| Similarity, k=2 | _Were the two most relevant chunks sufficient?_ |
| Similarity, k=6 | _Did the additional chunks add useful evidence or noise?_ |
| MMR, k=2 | _Did both results stay relevant while covering distinct information?_ |
| MMR, k=6 | _Did the larger, diversified set improve coverage?_ |

### Manual Evaluation

- Correct passages retrieved: _Evaluate each question after running the script._
- For the machine-learning/deep-learning corpus check: _Note whether results
  contain direct evidence or only loosely related passages._
- Similarity compared with MMR: _Record the observed difference; do not assume
  MMR is always better._
- `k=2` compared with `k=6`: _Record whether the extra results improved
  coverage or introduced irrelevant chunks._
- Semantic search compared with keyword matching: _Use the actual retrieved
  passages to decide whether meaning-based queries found useful evidence when
  their wording differed from the notes._

## Conclusion

_Complete after running the experiment. State what the retrieved passages show
about semantic search versus keyword matching for these particular questions.
Do not generalize beyond this small StudyBuddy notes collection._
