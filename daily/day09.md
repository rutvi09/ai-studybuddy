# Day 09 — Document Chunking & Embeddings

## What I Learned

Chunking breaks long documents into smaller, overlapping pieces before sending
them to a model or indexing them for search. `RecursiveCharacterTextSplitter`
tries natural boundaries, such as paragraphs, lines, and words, before splitting
at smaller character boundaries. Overlap repeats a small part of neighboring
chunks so related context is less likely to disappear at a boundary.

An embedding is a list of numbers that represents a piece of text. Texts with
similar meanings often have vectors that point in similar directions. Cosine
similarity compares those directions: scores closer to 1 indicate greater
similarity, scores near 0 indicate less directional similarity, and negative
scores indicate opposite directions.

## Chunking Experiment

I loaded the four Documents from the existing PDF and TXT files through
`studybuddy.loaders.load_all("data")` and split them independently. Overlap is
measured in characters.

| Chunk size | Overlap | Chunks | Chunks not ending in sentence punctuation |
|---:|---:|---:|---:|
| 300 | 50 | 16 | 9 of 16 |
| 1,000 | 150 | 4 | 0 of 4 |
| 2,000 | 300 | 4 | 0 of 4 |

These are actual results from `daily/day09_chunking_embeddings.py`. The
punctuation check is a simple heuristic: a chunk that does not end with `.`, `?`,
or `!` may have cut a sentence, but punctuation alone cannot prove whether a
sentence was split. I inspected the flagged endings: all nine sampled endings
were part of an unfinished sentence.

Smaller chunks create more, more focused pieces, but may separate a sentence or
its context. Larger chunks preserve more surrounding context and produce fewer
pieces, but use more input space per piece. Here the 1,000-character setting
covered each existing page/file in one chunk and passed the punctuation check;
the 2,000-character setting did not reduce the count further.

## Embeddings Experiment

I selected six sentences for embedding with
`sentence-transformers/all-MiniLM-L6-v2`: three about active recall, spaced
practice, and dividing study material into chunks, plus three about a fox,
baking bread, and Jupiter. The script is designed to calculate cosine
similarity for all 15 unique pairs with NumPy and print each measured score with
its related, unrelated, or cross-group label.

### Actual Similarity Results

The six experiment sentences were:

1. **Related:** Active recall helps a student remember a lesson by retrieving it
   from memory before checking the notes.
2. **Related:** Spaced practice improves learning by revisiting a topic over
   several days instead of studying it only once.
3. **Related:** Dividing study material into smaller chunks helps learners focus
   on one idea at a time.
4. **Unrelated:** A red fox searched for berries beside a snowy forest.
5. **Unrelated:** A chef baked a loaf of bread in a warm kitchen.
6. **Unrelated:** Jupiter has many moons and is the largest planet in our solar
   system.

| Result | Measured value |
|---|---|
| Sentence pairs calculated | Not available |
| Similarity scores | Not available |
| Highest-scoring cross-group pair | Not available |

The script loaded the four Documents and completed all three chunking
experiments, but could not start the embedding calculation. Initializing
`HuggingFaceEmbeddings` imported Sentence Transformers and Transformers. On the
latest run, Windows Application Control blocked the `torch._C` native DLL; an
earlier attempt was blocked while importing `regex._regex`. Pip reported that
the dependencies, including PyTorch and Sentence Transformers, are installed,
but the model weights were not downloaded. I did not invent similarity scores.

### One Surprising Pair

The script identifies the highest-scoring pair across the related/unrelated
groups as a pair worth inspecting. No pair or score could be identified until
the embeddings backend can run. Similarity is a model score, not proof that two
sentences mean exactly the same thing.

## My Chunk Size Choice

I chose 1,000 characters with 150 characters of overlap for these sample notes.
It produced only four chunks, preserved the existing page/file boundaries, and
none of those chunks failed the sentence-ending punctuation check. A much
longer or differently formatted document should be tested again rather than
assuming this is the best size for every use case.

## Challenges Faced

The existing PDF was being treated as text by Git, whose line-ending conversion
can invalidate a PDF's cross-reference offsets. I repaired its PDF structure
without changing its extracted page text, verified all three pages in strict
mode, and marked data PDFs as binary in `.gitattributes` to prevent that
conversion. The Hugging Face integration and PyTorch installed, but Windows
Application Control blocked native PyTorch/Transformers dependencies before
the model could load. The final unit-test run passed all 25 tests; the complete
challenge script still exits during the embeddings phase.

## Summary

Chunk size controls the balance between focused pieces and retained context.
Embeddings turn sentences into vectors, and cosine similarity compares their
directions to help estimate semantic relatedness. Any scores need to be
interpreted in context: related sentences may differ, and unrelated sentences
can still share vocabulary or topics.
