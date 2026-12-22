
import pickle

import faiss

from pathlib import Path

from src.document_processor import (
    extract_pdf_pages,
    split_documents,
)
from src.embeddings import embed_documents


# Defining project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "built_in"
VECTOR_STORE_PATH = PROJECT_ROOT / "vector_store"

INDEX_PATH = VECTOR_STORE_PATH / "medical.index"
CHUNKS_PATH = VECTOR_STORE_PATH / "chunks.pkl"

TEMP_INDEX_PATH = VECTOR_STORE_PATH / "medical.tmp.index"
TEMP_CHUNKS_PATH = VECTOR_STORE_PATH / "chunks.tmp.pkl"


def main():
    # Finding all available PDF documents
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"PDF directory not found: {DATA_PATH}"
        )

    pdf_files = sorted(DATA_PATH.rglob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {DATA_PATH}"
        )

    print(f"\nTotal PDF files: {len(pdf_files)}")

    # Extracting pages from all PDFs
    documents = []

    for pdf_path in pdf_files:
        extracted_pages = extract_pdf_pages(str(pdf_path))
        documents.extend(extracted_pages)

    if not documents:
        raise ValueError("No readable PDF pages were extracted.")

    print(f"\nTotal extracted pages: {len(documents)}")

    # Splitting extracted pages into chunks
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No document chunks were generated.")

    print(f"\nTotal chunks: {len(chunks)}")

    # Generating normalized document embeddings
    document_vectors = embed_documents(chunks)

    print(f"\nEmbedding shape: {document_vectors.shape}")

    # Creating a FAISS inner-product index
    dimension = document_vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(document_vectors)

    print(f"\nTotal vectors stored: {index.ntotal}")

    VECTOR_STORE_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        # Saving temporary vector store files
        faiss.write_index(
            index,
            str(TEMP_INDEX_PATH),
        )

        with open(TEMP_CHUNKS_PATH, "wb") as file:
            pickle.dump(
                chunks,
                file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        # Replacing the existing vector store after successful creation
        TEMP_INDEX_PATH.replace(INDEX_PATH)
        TEMP_CHUNKS_PATH.replace(CHUNKS_PATH)

    finally:
        # Removing incomplete temporary files
        TEMP_INDEX_PATH.unlink(missing_ok=True)
        TEMP_CHUNKS_PATH.unlink(missing_ok=True)

    print("\nFAISS index saved successfully!")
    print("Document chunks saved successfully!")
    print("\nVECTOR STORE BUILD COMPLETED!")


if __name__ == "__main__":
    main()