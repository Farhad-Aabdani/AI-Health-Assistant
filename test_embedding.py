
from pathlib import Path

from src.document_processor import extract_pdf_pages, split_documents
from src.embeddings import embed_documents, embed_query


# Loading one PDF
pdf_files = list(Path("data/built_in").rglob("*.pdf"))

documents = extract_pdf_pages(str(pdf_files[0]))

# Spliting PDF into chunks
chunks = split_documents(documents)
# Generating document embeddings
document_vectors = embed_documents(chunks)

# Generating a user query embedding
query = "Diabetes mein kya khana chahiye?"
query_vector = embed_query(query)


# Display results
print("Total chunks:", len(chunks))
print("Document embeddings shape:", document_vectors.shape)
print("Query embedding shape:", query_vector.shape)
