from itertools import combinations
from pathlib import Path
import re

import numpy as np
from langchain_core.documents import Document

from studybuddy.kb import get_embeddings, split_docs
from studybuddy.loaders import load_all


CHUNK_CONFIGURATIONS = (
    (300, 50),
    (1000, 150),
    (2000, 300),
)

SENTENCES = (
    (
        "Active recall helps a student remember a lesson by retrieving it from "
        "memory before checking the notes.",
        "Spaced practice improves learning by revisiting a topic over several "
        "days instead of studying it only once.",
        "Dividing study material into smaller chunks helps learners focus on one "
        "idea at a time.",
    ),
    (
        "A red fox searched for berries beside a snowy forest.",
        "A chef baked a loaf of bread in a warm kitchen.",
        "Jupiter has many moons and is the largest planet in our solar system.",
    ),
)


def sentence_boundary_check(chunk: str) -> bool:
    """Return whether a chunk appears to end at sentence punctuation."""
    trimmed_chunk = chunk.rstrip()
    return bool(re.search(r"""[.!?]["')\]]*$""", trimmed_chunk))


def print_chunking_results(documents: list[Document]) -> None:
    print("Loaded documents:", len(documents))
    for chunk_size, chunk_overlap in CHUNK_CONFIGURATIONS:
        chunks = split_docs(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        unfinished_chunks = sum(
            not sentence_boundary_check(chunk.page_content) for chunk in chunks
        )

        print(
            f"\nChunk size {chunk_size} characters "
            f"(overlap {chunk_overlap}): {len(chunks)} chunks"
        )
        print(
            "Chunks not ending with sentence punctuation "
            f"(simple heuristic): {unfinished_chunks}/{len(chunks)}"
        )
        for number, chunk in enumerate(chunks[:2], start=1):
            print(
                f"Sample {number}: {len(chunk.page_content)} characters; "
                f"source={chunk.metadata.get('file_name', 'unknown')}"
            )
            print(repr(chunk.page_content[:400]))


def print_similarity_results() -> None:
    sentences = [sentence for group in SENTENCES for sentence in group]
    labels = ["Related"] * len(SENTENCES[0]) + ["Unrelated"] * len(SENTENCES[1])

    vectors = np.asarray(get_embeddings().embed_documents(sentences), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(sentences):
        raise ValueError("The embedding model returned an unexpected number of vectors.")

    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("The embedding model returned a zero-length sentence vector.")

    print("\nSentence embeddings: cosine similarity for every unique pair")
    print(f"{'Pair':<7} {'Group':<16} {'Similarity':>10}  Sentence pair")
    print("-" * 125)
    pair_scores: list[tuple[int, int, float]] = []
    for pair_number, (left, right) in enumerate(
        combinations(range(len(sentences)), 2),
        start=1,
    ):
        similarity = float(
            np.dot(vectors[left], vectors[right]) / (norms[left] * norms[right])
        )
        if labels[left] == labels[right] == "Related":
            group = "Related pair"
        elif labels[left] == labels[right] == "Unrelated":
            group = "Unrelated pair"
        else:
            group = "Cross-group"
        pair_scores.append((left, right, similarity))
        print(
            f"{left + 1}&{right + 1:<5} {group:<16} {similarity:>10.3f}  "
            f"{sentences[left][:43]} ... / {sentences[right][:43]} ..."
        )

    surprising_pair = max(
        (
            pair
            for pair in pair_scores
            if labels[pair[0]] != labels[pair[1]]
        ),
        key=lambda pair: pair[2],
    )
    left, right, similarity = surprising_pair
    print("\nSentence list:")
    for number, (label, sentence) in enumerate(zip(labels, sentences), start=1):
        print(f"{number}. [{label}] {sentence}")
    print(
        "\nHighest-scoring cross-group pair (worth inspecting): "
        f"{similarity:.3f}"
    )
    print(f"  {left + 1}. {sentences[left]}")
    print(f"  {right + 1}. {sentences[right]}")


def main() -> None:
    data_folder = Path("data")
    documents = load_all("data")
    if not documents:
        print(f"No supported PDF or TXT documents found in {data_folder.resolve()}.")
        return

    print_chunking_results(documents)
    print_similarity_results()


if __name__ == "__main__":
    main()
