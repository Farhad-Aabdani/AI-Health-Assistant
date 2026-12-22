
import faiss
import pickle

from pathlib import Path
from src.retriever import retrieve_documents


# Loading FAISS index
vector_store_path = Path("vector_store")

index = faiss.read_index(
    str(vector_store_path / "medical.index")
)


# Loading document chunks
with open(vector_store_path / "chunks.pkl", "rb") as file:
    chunks = pickle.load(file)


print("Total vectors:", index.ntotal)
print("Total chunks:", len(chunks))


# Testing document retrieval
query = "diabetes mein kya khana chahiye?"
results = retrieve_documents(
    query=query,
    index=index,
    chunks=chunks,
    top_k=5,
    min_score=0.0,
)


# Displaying retrieval results
print("\n========== RETRIEVAL RESULTS ==========")

if not results:
    print("No relevant documents found.")

else:
    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print("Similarity Score:", result["score"])
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Category:", result["category"])
        print("Content:")
        print(result["content"])
        print("-" * 60)
