import os
import json
import hashlib
import numpy as np
import re
import faiss

from collections import defaultdict
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ---------------- CONFIG ----------------
EMBEDDING_MODEL = "intfloat/e5-small-v2"
CHUNK_FILE = "data/processed_chunks.json"
EMBED_FILE = "data/processed_embeddings.npy"
META_FILE = "data/embedding_meta.json"

model = SentenceTransformer(EMBEDDING_MODEL)

# Reuse the in-memory FAISS index across queries while the chunk collection
# remains unchanged.
_faiss_index = None
_faiss_signature = None

RESULT_SECTION_TERMS = [
    "results", "experiments", "evaluation", "findings",
    "analysis", "outcomes", "performance", "comparison"
]

OUTCOME_LANGUAGE_TERMS = [
    "significant", "no significant difference",
    "outperformed", "performed better", "higher than", "lower than",
    "improved", "declined", "equivalent", "similar performance",
    "effect size", "confidence interval", "p <", "p ="
]

NON_EVIDENCE_TERMS = [
    "introduction", "background", "related work",
    "survey", "overview", "methodology"
]


def _evidence_likelihood(text: str) -> float:
    """
    Estimate how likely a chunk contains evaluated outcomes.
    Pure heuristic, domain-agnostic.
    """
    t = text.lower()
    score = 0.0

    for k in RESULT_SECTION_TERMS:
        if k in t:
            score += 0.15

    for k in OUTCOME_LANGUAGE_TERMS:
        if k in t:
            score += 0.10

    for k in NON_EVIDENCE_TERMS:
        if k in t:
            score -= 0.10

    return score


def _tokenize(text: str) -> list:
    """
    Normalize text into lowercase alphanumeric tokens.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def _compute_bm25_scores(chunks, query_text):
    """
    Compute BM25 scores for all chunks using normalized tokens.
    """
    tokenized_corpus = [
        _tokenize(c["text"])
        for c in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = _tokenize(query_text)

    scores = bm25.get_scores(query_tokens)

    return scores


def build_query_text(structured_query: dict) -> str:
    """
    Query remains semantic, but nudged toward outcomes.
    """
    return (
        "query: results outcomes effect size evaluation impact "
        f"{structured_query.get('model_a', '')} "
        f"{structured_query.get('task', '')} "
        f"{structured_query.get('model_b', '')} "
        f"{structured_query.get('metric', '')} "
        f"{structured_query.get('dataset', '')}"
    ).strip()


def _load_chunks_from_disk():
    with open(CHUNK_FILE, encoding="utf-8") as f:
        return json.load(f)


def _chunks_signature(chunks):
    hasher = hashlib.sha256()
    hasher.update(EMBEDDING_MODEL.encode("utf-8"))

    for c in chunks:
        hasher.update(c["paper_id"].encode("utf-8"))
        hasher.update(c["text"][:200].encode("utf-8"))

    return hasher.hexdigest()


def _compute_and_cache_embeddings(chunks):
    texts = [f"passage: {c['text']}" for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    np.save(EMBED_FILE, embeddings)

    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump({"signature": _chunks_signature(chunks)}, f)

    return embeddings


def _load_or_create_embeddings(chunks):
    signature = _chunks_signature(chunks)

    if os.path.exists(EMBED_FILE) and os.path.exists(META_FILE):
        try:
            with open(META_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)

            if meta.get("signature") == signature:
                embeddings = np.load(EMBED_FILE)
                if len(embeddings) == len(chunks):
                    return np.asarray(embeddings, dtype=np.float32)

        except Exception:
            pass

    return _compute_and_cache_embeddings(chunks)


def _get_faiss_index(embeddings, chunks):
    """
    Build or reuse an exact FAISS inner-product index.

    The document embeddings are normalized, so inner product is equivalent
    to cosine similarity.
    """
    global _faiss_index, _faiss_signature

    signature = _chunks_signature(chunks)

    if (
        _faiss_index is not None
        and _faiss_signature == signature
    ):
        return _faiss_index

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise ValueError(
            "Embedding matrix must be 2D and contain one vector per chunk"
        )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    _faiss_index = index
    _faiss_signature = signature

    return _faiss_index


def _compute_faiss_similarity_scores(query_embedding, embeddings, chunks):
    """
    Return one exact FAISS similarity score for every chunk, in original
    chunk order. Searching all vectors preserves the existing hybrid ranking.
    """
    index = _get_faiss_index(embeddings, chunks)

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    faiss_scores, faiss_indices = index.search(
        query_embedding,
        index.ntotal
    )

    semantic_scores = np.empty(len(chunks), dtype=np.float32)

    semantic_scores[faiss_indices[0]] = faiss_scores[0]

    return semantic_scores


def retrieve_top_k_per_paper(
    structured_query: dict,
    k: int = 3,
    chunks: list | None = None
):
    """
    Retrieve top-k evidence-biased chunks PER paper.
    """

    if structured_query is None:
        raise ValueError("structured_query is required")

    if chunks is None:
        chunks = _load_chunks_from_disk()

    if not chunks:
        return {}

    embeddings = _load_or_create_embeddings(chunks)

    query_text = build_query_text(structured_query)

    query_embedding = model.encode(
        [query_text],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # FAISS exact inner-product search.
    # Since both document and query embeddings are normalized,
    # these scores are equivalent to cosine similarity.
    semantic_scores = _compute_faiss_similarity_scores(
        query_embedding,
        embeddings,
        chunks
    )

    bm25_scores = _compute_bm25_scores(chunks, query_text)

    # --- normalize BM25 (important) ---
    bm25_scores = (
        (bm25_scores - np.min(bm25_scores))
        / (np.max(bm25_scores) - np.min(bm25_scores) + 1e-8)
    )

    # --- weight tuning ---
    alpha = 0.7  # dense weight (70% semantic, 30% keyword)

    combined_scores = []

    for idx, chunk in enumerate(chunks):
        evidence_boost = _evidence_likelihood(
            chunk.get("text", "")
        )

        score = (
            alpha * semantic_scores[idx] +
            (1 - alpha) * bm25_scores[idx] +
            evidence_boost
        )

        combined_scores.append(float(score))

    # Safety check: every chunk must have exactly one score.
    if len(combined_scores) != len(chunks):
        raise RuntimeError(
            f"Score count mismatch: "
            f"{len(combined_scores)} scores for {len(chunks)} chunks"
        )

    paper_groups = defaultdict(list)

    for idx, chunk in enumerate(chunks):
        paper_groups[chunk["paper_id"]].append((idx, chunk))

    results = {}

    for paper_id, items in paper_groups.items():
        indices = [i for i, _ in items]
        scores = [combined_scores[i] for i in indices]
        top_pos = np.argsort(scores)[::-1][:k]

        results[paper_id] = [items[p][1] for p in top_pos]

    return results
