
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


MODEL_NAME = "intfloat/multilingual-e5-base"


# Loading and caching the multilingual embedding model
@lru_cache(maxsize=1)
def load_embedding_model():
    return SentenceTransformer(
        MODEL_NAME,
        local_files_only=True,
    )


# Generating normalized embeddings for document chunks
def embed_documents(documents: list[Document]):
    if not documents:
        raise ValueError("No documents provided.")

    model = load_embedding_model()

    # Adding the E5 passage prefix
    texts = [
        f"passage: {doc.page_content}"
        for doc in documents
    ]

    return model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )


# Generating a normalized embedding for a user query
def embed_query(query: str):
    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    model = load_embedding_model()

    # Adding the E5 query prefix
    return model.encode(
        f"query: {query}",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )