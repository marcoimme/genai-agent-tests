"""
Level 2 — Embedding similarity (fast screening).

Compares responses via cosine similarity of embeddings.
High similarity → skip the expensive LLM judge.
"""

import numpy as np

from config import EMBEDDING_MODEL, client


def get_embedding(text: str) -> list[float]:
    """Gets the embedding for a text."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def similarity_check(
    response_a: str,
    response_b: str,
    threshold: float = 0.92,
) -> dict:
    """
    Vector comparison between the baseline response and the new model's response.

    If similarity is very high (>threshold), the responses are
    likely equivalent and we can skip the judge.
    """
    emb_a = get_embedding(response_a)
    emb_b = get_embedding(response_b)
    sim = cosine_similarity(emb_a, emb_b)

    return {
        "similarity": round(sim, 4),
        "above_threshold": sim >= threshold,
        "skip_judge": sim >= threshold,
    }
