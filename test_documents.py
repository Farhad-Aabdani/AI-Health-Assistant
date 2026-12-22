# # # from pathlib import Path
# # # from src.document_processor import extract_pdf_pages, split_documments

# # # pdf_files = list(Path("data/built_in").rglob("*.pdf"))

# # # if not pdf_files:
# # #     print("No PDF file exists farhad")
# # # else:
# # #     pdf_path = pdf_files[0]

# # #     documents = extract_pdf_pages(str(pdf_path))
# # #     chunks = split_documments(documents)

# # #     print("PDF: ",pdf_path.name)
# # #     print("Pages extracted: ",len(documents))
# # #     print("Total chunks: ",len(chunks))

# # #     if chunks:
# # #         print("\nFirst chunk Metadata:")
# # #         print(chunks[0].metadata)

# # #         print("\nFirst chunk text:")
# # #         print(chunks[0].page_content[-200:])

# # #         print("\nSeconod chunk text:")
# # #         print(chunks[1].page_content[:200])


# # from pypdf import PdfReader

# # pdf_path = "data/built_in/diabetes/6392-2-Diabetes-basic-diet-advice-for-newly-diagnosed.pdf"

# # reader = PdfReader(pdf_path)

# # page = reader.pages[1]

# # text = page.extract_text(extraction_mode="layout")

# # print(text)


# # from pathlib import Path
# # from src.document_processor import extract_pdf_pages

# # pdf_path = Path(
# #     "data/built_in/physical_activity/"
# #     "Physical_Activity_Guidelines_2nd_edition.pdf"
# # )

# # documents = extract_pdf_pages(str(pdf_path))

# # for doc in documents:
# #     if doc.metadata["page"] == 35:
# #         print(doc.page_content)


# from pathlib import Path
# from src.document_processor import extract_pdf_pages, split_documents
# from src.embeddings import embed_documents, embed_query
# import numpy as np

# pdf_path = Path(
#     "data/built_in/diabetes/"
#     "6392-2-Diabetes-basic-diet-advice-for-newly-diagnosed.pdf"
# )

# documents = extract_pdf_pages(str(pdf_path))
# chunks = split_documents(documents)

# # Generate embeddings
# document_vectors = embed_documents(chunks)

# # Oily fish query
# query = "How much oily fish should people eat?"
# query_vector = embed_query(query)

# # Calculate similarity with every chunk
# scores = np.dot(document_vectors, query_vector)

# # Find oily fish chunk
# print("\n========== OILY FISH CHUNK ==========")

# for index, chunk in enumerate(chunks):

#     if "oily fish" in chunk.page_content.lower():

#         print("\nChunk ID:", index)
#         print("Similarity Score:", scores[index])
#         print("Content:")
#         print(chunk.page_content)

# # Show top 5 chunks
# top_indices = np.argsort(scores)[::-1][:5]

# print("\n========== TOP 5 RESULTS ==========")

# for rank, index in enumerate(top_indices, start=1):

#     print(f"\nRank: {rank}")
#     print("Chunk ID:", index)
#     print("Similarity:", scores[index])
#     print("Source:", chunks[index].metadata["source"])
#     print("Page:", chunks[index].metadata["page"])
#     print("Content:", chunks[index].page_content)


from pathlib import Path
from src.document_processor import extract_pdf_pages

pdf_files = [
    Path("data/built_in/nutritions/9789240101876-eng.pdf"),
    Path("data/built_in/heart_health/bhf0090-bhf-a6-heart-attack-booklet-v25-web.pdf")
]

for pdf_path in pdf_files:

    print("\n\n########################################")
    print("TESTING:", pdf_path.name)
    print("########################################")

    documents = extract_pdf_pages(str(pdf_path))

    print("Pages extracted:", len(documents))