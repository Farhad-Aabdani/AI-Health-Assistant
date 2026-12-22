
from src.rag_pipeline import load_vector_store

from src.retriever import (
    create_bm25_index,
    semantic_search,
    keyword_search,
    reciprocal_rank_fusion
)


# ==========================================
# 1. Load Vector Store
# ==========================================

print("\nLoading vector store...")

index, chunks = load_vector_store()

print("FAISS vectors:", index.ntotal)
print("Total chunks:", len(chunks))


# ==========================================
# 2. Create BM25 Index
# ==========================================

print("\nCreating BM25 index...")

bm25_index = create_bm25_index(chunks)

print("BM25 index created successfully!")


# ==========================================
# 3. Evaluation Queries
# ==========================================

test_queries = [
    "What foods should people with diabetes eat?",
    "What are good sources of protein for diabetics?",
    "How much oily fish should people eat?",
    "What foods are high in dietary fiber?",
    "What are the benefits of physical activity?",
    "How does the heart work?",
    "What causes a heart attack?",
    "What is a healthy diet?",
    "How much physical activity should adults do?",
    "How can people manage diabetes?"
]


# ==========================================
# 4. Display Retrieval Results
# ==========================================

def print_results(title: str, results: list, score_name: str):

    print(f"\n========== {title} ==========")

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"{score_name}: {result.get(score_name, result.get('score')):.6f}")

        print("Chunk ID:", result["chunk_id"])
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Category:", result["category"])

        print("Content:")
        print(result["content"][:300])


# ==========================================
# 5. Evaluate Oily Fish Target Chunk
# ==========================================

def check_oily_fish_target(results: list, method: str):

    target_source = (
        "6392-2-Diabetes-basic-diet-advice-for-newly-diagnosed.pdf"
    )

    print(f"\n========== OILY FISH: {method} ==========")

    target_found = False

    for rank, result in enumerate(results, start=1):

        if (
            target_source in result["source"]
            and "oily fish" in result["content"].lower()
        ):

            print("Target found!")
            print("Rank:", rank)
            print("Chunk ID:", result["chunk_id"])
            print("Source:", result["source"])
            print("Page:", result["page"])
            print("Score:", result.get("score", result.get("rrf_score")))

            print("\nTarget content:")
            print(result["content"])

            target_found = True
            break

    if not target_found:
        print("Target chunk NOT found in these results.")

    return target_found


# ==========================================
# 6. Run Evaluation
# ==========================================

for query in test_queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)


    # --------------------------------------
    # A. FAISS Semantic Search
    # --------------------------------------

    semantic_results = semantic_search(
        query=query,
        index=index,
        chunks=chunks,
        top_k=10
    )

    print_results(
        title="FAISS SEMANTIC RESULTS",
        results=semantic_results[:5],
        score_name="score"
    )


    # --------------------------------------
    # B. BM25 Keyword Search
    # --------------------------------------

    keyword_results = keyword_search(
        query=query,
        bm25_index=bm25_index,
        chunks=chunks,
        top_k=10
    )

    print_results(
        title="BM25 KEYWORD RESULTS",
        results=keyword_results[:5],
        score_name="score"
    )


    # --------------------------------------
    # C. Hybrid Retrieval using RRF
    # --------------------------------------

    hybrid_results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        top_k=5,
        rrf_k=60
    )

    print_results(
        title="HYBRID RRF RESULTS",
        results=hybrid_results,
        score_name="rrf_score"
    )


    # --------------------------------------
    # D. Special Oily Fish Evaluation
    # --------------------------------------

    if query == "How much oily fish should people eat?":

        print("\n" + "=" * 80)
        print("SPECIAL OILY FISH RETRIEVAL EVALUATION")
        print("=" * 80)

        faiss_found = check_oily_fish_target(
            semantic_results,
            "FAISS"
        )

        bm25_found = check_oily_fish_target(
            keyword_results,
            "BM25"
        )

        hybrid_found = check_oily_fish_target(
            hybrid_results,
            "HYBRID RRF"
        )

        print("\n========== OILY FISH COMPARISON ==========")

        print("FAISS found target:", faiss_found)
        print("BM25 found target:", bm25_found)
        print("Hybrid RRF found target:", hybrid_found)


# ==========================================
# 7. Evaluation Completed
# ==========================================

print("\n" + "=" * 80)
print("RETRIEVAL EVALUATION COMPLETED")
print("=" * 80)
