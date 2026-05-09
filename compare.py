"""
compare.py — Compare two artists' sonic fingerprints
------------------------------------------------------
Generates a side-by-side analysis of what makes each artist distinct
and how they relate to each other sonically.

Usage:
    python compare.py
"""

import numpy as np
from pipeline import (
    search_artist,
    get_artist_tracks,
    build_documents,
    build_vector_store,
    load_vector_store,
    build_rag_chain,
)
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import os


COMPARE_PROMPT = PromptTemplate(
    input_variables=["artist_a", "features_a", "artist_b", "features_b"],
    template="""
You are a music analyst. Compare the sonic identities of two artists using their audio feature data.

{artist_a} audio features:
{features_a}

{artist_b} audio features:
{features_b}

Write a 4-paragraph comparison covering:
1. What they share sonically (common ground)
2. Where {artist_a} is distinct
3. Where {artist_b} is distinct
4. If someone loves {artist_a}, which specific qualities would make them also enjoy {artist_b}?

Be specific, musical, and avoid vague generalisations.
""",
)


def get_avg_features(docs) -> dict:
    """Compute mean audio features across all a list of Documents."""
    feature_keys = [
        "danceability", "energy", "valence", "acousticness",
        "instrumentalness", "speechiness", "liveness", "loudness", "tempo",
    ]
    aggregated = {k: [] for k in feature_keys}
    for doc in docs:
        for k in feature_keys:
            v = doc.metadata.get(k)
            if v is not None:
                aggregated[k].append(v)

    return {k: round(float(np.mean(v)), 4) if v else None for k, v in aggregated.items()}


def summarise_features(artist_name: str, avg: dict) -> str:
    lines = [f"Average audio profile for {artist_name}:"]
    labels = {
        "danceability": "Danceability (0–1)",
        "energy": "Energy (0–1)",
        "valence": "Valence/positivity (0–1)",
        "acousticness": "Acousticness (0–1)",
        "instrumentalness": "Instrumentalness (0–1)",
        "speechiness": "Speechiness (0–1)",
        "liveness": "Liveness (0–1)",
        "loudness": "Loudness (dB)",
        "tempo": "Tempo (BPM)",
    }
    for k, label in labels.items():
        v = avg.get(k)
        lines.append(f"  {label}: {v if v is not None else 'N/A'}")
    return "\n".join(lines)


def ensure_store(artist_name: str):
    """Fetch data and build vector store if it doesn't exist yet."""
    if os.path.exists("./chroma_db"):
        print(f"Loading existing store for '{artist_name}'")
        store = load_vector_store(artist_name)
        # Quick check — if empty, rebuild
        if store._collection.count() > 0:
            # Also need docs for avg feature calc; re-fetch lightly
            docs = []
            results = store._collection.get(include=["metadatas", "documents"])
            from langchain.schema import Document
            for text, meta in zip(results["documents"], results["metadatas"]):
                docs.append(Document(page_content=text, metadata=meta))
            return store, docs

    artist = search_artist(artist_name)
    if not artist:
        raise ValueError(f"Artist '{artist_name}' not found")
    tracks = get_artist_tracks(artist["id"])[:40]
    docs = build_documents(artist_name, tracks)
    store = build_vector_store(docs, artist_name)
    return store, docs


def compare_artists(artist_a: str, artist_b: str):
    print(f"\n=== Loading data for {artist_a} ===")
    store_a, docs_a = ensure_store(artist_a)

    print(f"\n=== Loading data for {artist_b} ===")
    store_b, docs_b = ensure_store(artist_b)

    avg_a = get_avg_features(docs_a)
    avg_b = get_avg_features(docs_b)

    summary_a = summarise_features(artist_a, avg_a)
    summary_b = summarise_features(artist_b, avg_b)

    llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
    prompt = COMPARE_PROMPT.format(
        artist_a=artist_a,
        features_a=summary_a,
        artist_b=artist_b,
        features_b=summary_b,
    )

    print(f"\n=== Generating comparison ===")
    result = llm.invoke(prompt)

    print("\n" + "═" * 60)
    print(f"SONIC COMPARISON: {artist_a.upper()} vs {artist_b.upper()}")
    print("═" * 60)
    print(f"\n{summary_a}\n")
    print(f"{summary_b}\n")
    print("─" * 60)
    print(result.content)


if __name__ == "__main__":
    a = input("First artist: ").strip()
    b = input("Second artist: ").strip()
    compare_artists(a, b)
