
import re

from rank_bm25 import BM25Okapi

from src.embeddings import embed_query


# Retrieving relevant chunks using FAISS similarity search
def retrieve_documents(
    query: str,
    index,
    chunks: list,
    top_k: int = 5,
    min_score: float = 0.85,
):
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not chunks or index.ntotal == 0:
        return []

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and document chunks have different sizes."
        )

    top_k = min(top_k, index.ntotal)

    query_vector = embed_query(query)

    scores, ids = index.search(
        query_vector.reshape(1, -1),
        top_k,
    )

    relevant_results = []

    for score, chunk_id in zip(scores[0], ids[0]):
        if chunk_id == -1 or score < min_score:
            continue

        chunk = chunks[int(chunk_id)]

        relevant_results.append({
            "chunk_id": int(chunk_id),
            "content": chunk.page_content,
            "source": chunk.metadata.get("source", "Unknown"),
            "page": chunk.metadata.get("page", "Unknown"),
            "category": chunk.metadata.get("category", "Unknown"),
            "score": float(score),
        })

    return relevant_results


# Tokenizing text for keyword-based retrieval
def tokenize_text(text: str) -> list[str]:
    return re.findall(
        r"\b\w+\b",
        text.lower(),
    )


# Creating a BM25 index from document chunks
def create_bm25_index(chunks: list):
    if not chunks:
        raise ValueError("Cannot create BM25 index without chunks.")

    tokenized_documents = [
        tokenize_text(chunk.page_content)
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_documents)


# Retrieving semantically similar chunks using FAISS
def semantic_search(
    query: str,
    index,
    chunks: list,
    top_k: int = 10,
):
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not chunks or index.ntotal == 0:
        return []

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and document chunks have different sizes."
        )

    top_k = min(top_k, index.ntotal)

    query_vector = embed_query(query)

    scores, ids = index.search(
        query_vector.reshape(1, -1),
        top_k,
    )

    results = []

    for score, chunk_id in zip(scores[0], ids[0]):
        if chunk_id == -1:
            continue

        chunk = chunks[int(chunk_id)]

        results.append({
            "chunk_id": int(chunk_id),
            "content": chunk.page_content,
            "source": chunk.metadata.get("source", "Unknown"),
            "page": chunk.metadata.get("page", "Unknown"),
            "category": chunk.metadata.get("category", "Unknown"),
            "score": float(score),
        })

    return results


# Retrieving keyword-relevant chunks using BM25
def keyword_search(
    query: str,
    bm25_index,
    chunks: list,
    top_k: int = 10,
):
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not chunks:
        return []

    tokenized_query = tokenize_text(query)

    if not tokenized_query:
        return []

    scores = bm25_index.get_scores(tokenized_query)

    ranked_ids = scores.argsort()[::-1][:top_k]

    results = []

    for chunk_id in ranked_ids:
        score = float(scores[chunk_id])

        if score <= 0:
            continue

        chunk = chunks[int(chunk_id)]

        results.append({
            "chunk_id": int(chunk_id),
            "content": chunk.page_content,
            "source": chunk.metadata.get("source", "Unknown"),
            "page": chunk.metadata.get("page", "Unknown"),
            "category": chunk.metadata.get("category", "Unknown"),
            "score": score,
        })

    return results


# Combining semantic and keyword rankings using RRF
def reciprocal_rank_fusion(
    semantic_results: list,
    keyword_results: list,
    top_k: int = 5,
    rrf_k: int = 60,
):
    fused_scores = {}
    chunk_data = {}

    retrieval_lists = [
        semantic_results,
        keyword_results,
    ]

    for results in retrieval_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            rrf_score = 1 / (rrf_k + rank)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0) + rrf_score
            )

            chunk_data.setdefault(chunk_id, result)

    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    final_results = []

    for chunk_id, score in ranked_chunks[:top_k]:
        result = chunk_data[chunk_id].copy()
        result["rrf_score"] = float(score)

        final_results.append(result)

    return final_results