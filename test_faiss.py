# # # import faiss
# # # import numpy as np

# # # from pathlib import Path
# # # from src.document_processor import extract_pdf_pages, split_documents
# # # from src.embeddings import embed_documents, embed_query
# # # from src.llm import generate_response
# # # # finding pdf files
# # # pdf_files = list(Path("data/built_in").rglob("*.pdf"))

# # # # extracting and spliting documents
# # # documents = []
# # # for pdf_path in pdf_files:
# # #     pdf = extract_pdf_pages(str(pdf_path))
# # #     documents.extend(pdf)

# # # print("Total PDF files: ",len(pdf_files))
# # # print("Total extracted pages :",len(documents))

# # # chunks = split_documents(documents)
# # # print("Total Chunks :",len(chunks))


# # # # Generating embeddings
# # # document_vectors = embed_documents(chunks)

# # # print("Document embeddings: ",document_vectors.shape)

# # # # getting embedding dimensions/features
# # # dimension = document_vectors.shape[1]

# # # #creating FAISS index
# # # index = faiss.IndexFlatIP(dimension)

# # # print("FAISS INDEX CREATED")

# # # # Adding document embedding to FAISS so that FAISS can search and store embed vector
# # # index.add(document_vectors)
# # # print("Total Vector Stored :",index.ntotal)


# # # # Retrieval score evaluation

# # # test_queries = [
# # #     "What are the symptoms of kidney cancer?",
# # #     "What are the risk factors for heart disease?",
# # #     "What foods should people with diabetes eat?",
# # #     "How much physical activity should adults do each week?",
# # #     "What is the capital of Pakistan?"
# # # ]

# # # for query in test_queries:

# # #     print("\n" + "=" * 60)
# # #     print("QUERY:", query)
# # #     print("=" * 60)

# # #     query_vector = embed_query(query)

# # #     scores, ids = index.search(
# # #         query_vector.reshape(1, -1),
# # #         5
# # #     )

# # #     for rank, (score, chunk_id) in enumerate(
# # #         zip(scores[0], ids[0]), start=1
# # #     ):
# # #         if chunk_id == -1:
# # #             continue

# # #         chunk = chunks[chunk_id]

# # #         print(f"\nRank: {rank}")
# # #         print(f"Similarity Score: {score:.4f}")
# # #         print(f"Source: {chunk.metadata['source']}")
# # #         print(f"Page: {chunk.metadata['page']}")
# # #         print(f"Content: {chunk.page_content[:300]}")

# # # # combining retrieved chunks into context
# # # # retrieved_chunks = []
# # # # for chunk_id in ids[0]:
# # # #     if chunk_id == -1:
# # # #         continue

# # # #     chunk = chunks[chunk_id]

# # # #     retrieved_chunks.append(
# # # #         f"""
# # # #         Source: {chunk.metadata["source"]}
# # # #         Page: {chunk.metadata["page"]}

# # # #         Content: {chunk.page_content}
# # # #         """
# # # #     )

# # # # context = "\n\n".join(retrieved_chunks)

# # # # # constructing RAG prompt

# # # # # 9. Construct improved RAG prompt

# # # # prompt = f"""
# # # # You are an AI Healthcare Information Assistant.

# # # # LANGUAGE:
# # # # - Respond entirely in natural Roman Urdu when the user asks in Roman Urdu.
# # # # - Use standard English medical and technical terms where appropriate.
# # # # - Never use Hindi vocabulary or Devanagari script.
# # # # - Prefer simple, commonly understood Pakistani Roman Urdu.
# # # # - Do not translate medical terms unnecessarily.

# # # # STRICT SOURCE GROUNDING:
# # # # - Use only the provided context.
# # # # - Do not add medical facts from your pretrained knowledge.
# # # # - Do not make assumptions or unsupported conclusions.
# # # # - Do not exaggerate or change the meaning of source statements.
# # # # - Distinguish explicitly stated facts from examples.
# # # # - If the context does not answer something, say so.
# # # # - Never turn a preference into a strict prohibition.
# # # # - Never recommend avoiding a food unless the context explicitly says so.
# # # # - Preserve quantities and serving recommendations exactly.
# # # # - Do not convert servings into glasses, portions, or other units.
# # # # - Clearly distinguish between recommended, preferred, and restricted foods.

# # # # CITATIONS:
# # # # - Cite relevant claims using [Source: filename, Page: X].
# # # # - Use only filenames and page numbers provided in the context.
# # # # - Never invent a citation.

# # # # MEDICAL SAFETY:
# # # # - Do not diagnose diseases.
# # # # - Do not prescribe medication or treatment.
# # # # - Do not provide personalized medical instructions.
# # # # - Encourage users to consult qualified healthcare professionals.

# # # # RESPONSE FORMAT:
# # # # - Answer the user's question directly.
# # # # - Use clear headings and bullet points.
# # # # - Keep the answer concise and understandable.
# # # # - Do not repeat information unnecessarily.
# # # # - Use grammatically correct and natural Roman Urdu.
# # # # - Keep sentences short and technically accurate.
# # # # - Do not generate Urdu or Hindi script.
# # # # - Do not use unusual or fabricated Roman Urdu words.
# # # # - Preserve English technical terms such as Glycaemic Index,
# # # #   carbohydrates, glucose, and blood sugar.
# # # # - Explain technical concepts using simple Roman Urdu.
# # # # - If unable to explain a concept accurately, use its
# # # #   original English terminology instead of inventing words.

# # # # CONTEXT:
# # # # {context}

# # # # USER QUESTION:
# # # # {query}

# # # # ANSWER:
# # # # """

# # # # # Generating response using OpenRouter LLM

# # # # # STAGE 1: Generate an accurate English answer
# # # # english_prompt = prompt + """

# # # # LANGUAGE:
# # # # - Respond entirely in English.
# # # # - Use simple and clear medical language.
# # # # - Follow all source-grounding and medical safety rules above.
# # # # """

# # # # english_answer = generate_response(english_prompt)


# # # # # STAGE 2: Translate the answer into Roman Urdu
# # # # translation_prompt = f"""
# # # # Translate the following English answer into Pakistani Roman Urdu.

# # # # STRICT RULES:
# # # # - Write ONLY in Roman Urdu using English alphabets (A-Z).
# # # # - NEVER use Urdu, Arabic, or Persian script.
# # # # - Do not write in Urdu script under any circumstances.
# # # # - Keep technical terms in English where appropriate.
# # # # - Preserve the original meaning, facts, and citations.
# # # # - Do not add new information.
# # # # - Return only the translated answer.

# # # # English Answer:
# # # # {english_answer}

# # # # ROMAN URDU TRANSLATION:
# # # # """

# # # # roman_urdu_answer = generate_response(translation_prompt)

# # # # print("\\n---------------- AI HEALTH ASSISTANT ----------------")
# # # # print(roman_urdu_answer)






# # import faiss
# # from src.retriever import retrieve_documents
# # from pathlib import Path
# # from src.document_processor import extract_pdf_pages, split_documents
# # from src.embeddings import embed_documents, embed_query


# # # ==========================================
# # # 1. FIND PDF FILES
# # # ==========================================

# # pdf_files = list(Path("data/built_in").rglob("*.pdf"))


# # # ==========================================
# # # 2. EXTRACT DOCUMENTS
# # # ==========================================

# # documents = []

# # for pdf_path in pdf_files:
# #     pdf = extract_pdf_pages(str(pdf_path))
# #     documents.extend(pdf)

# # print("Total PDF files:", len(pdf_files))
# # print("Total extracted pages:", len(documents))


# # # ==========================================
# # # 3. SPLIT DOCUMENTS INTO CHUNKS
# # # ==========================================

# # chunks = split_documents(documents)

# # print("Total Chunks:", len(chunks))


# # # ==========================================
# # # 4. GENERATE DOCUMENT EMBEDDINGS
# # # ==========================================

# # document_vectors = embed_documents(chunks)

# # print("Document embeddings:", document_vectors.shape)


# # # ==========================================
# # # 5. CREATE FAISS INDEX
# # # ==========================================

# # dimension = document_vectors.shape[1]

# # index = faiss.IndexFlatIP(dimension)

# # print("FAISS INDEX CREATED")

# # index.add(document_vectors)

# # print("Total Vectors Stored:", index.ntotal)

# # # ==========================================
# # # 6. TEST RETRIEVAL FUNCTION
# # # ==========================================

# # query = "What foods should people with diabetes eat?"

# # results = retrieve_documents(
# #     query=query,
# #     index=index,
# #     chunks=chunks
# # )

# # if not results:
# #     print("No relevant documents found.")

# # else:
# #     for rank, result in enumerate(results, start=1):

# #         print(f"\nRank: {rank}")
# #         print(f"Score: {result['score']:.4f}")
# #         print(f"Source: {result['source']}")
# #         print(f"Page: {result['page']}")
# #         print(f"Category: {result['category']}")
# #         print(f"Content: {result['content'][:300]}")


# # # Experimental threshold
# # min_score = 0.85

# # # Number of chunks to retrieve
# # top_k = 5


# # for query in test_queries:

# #     print("\n" + "=" * 60)
# #     print("QUERY:", query)
# #     print("=" * 60)

# #     # Generate query embedding
# #     query_vector = embed_query(query)

# #     # Search in FAISS
# #     scores, ids = index.search(
# #         query_vector.reshape(1, -1),
# #         top_k
# #     )

# #     relevant_results = []

# #     # Evaluate retrieved results
# #     for rank, (score, chunk_id) in enumerate(
# #         zip(scores[0], ids[0]), start=1
# #     ):

# #         if chunk_id == -1:
# #             continue

# #         # Apply similarity threshold
# #         if score < min_score:
# #             continue

# #         chunk = chunks[chunk_id]

# #         relevant_results.append(chunk)

# #         print(f"\nRank: {rank}")
# #         print(f"Similarity Score: {score:.4f}")
# #         print(f"Source: {chunk.metadata['source']}")
# #         print(f"Page: {chunk.metadata['page']}")
# #         print("Content:")
# #         print(chunk.page_content[:300])

# #     # Check whether any results passed the threshold
# #     if not relevant_results:
# #         print("\nNo sufficiently similar content found.")

# #     else:
# #         print(
# #             f"\nTotal results passing threshold: "
# #             f"{len(relevant_results)}"
# #         )


# import faiss
# from pathlib import Path

# from src.document_processor import extract_pdf_pages, split_documents
# from src.embeddings import embed_documents
# from src.retriever import retrieve_documents


# # ==========================================
# # 1. Find all built-in PDF files
# # ==========================================

# pdf_files = list(Path("data/built_in").rglob("*.pdf"))

# print(f"\nTotal PDF files: {len(pdf_files)}")


# # ==========================================
# # 2. Extract text from all PDF files
# # ==========================================

# documents = []

# for pdf_path in pdf_files:
#     extracted_pages = extract_pdf_pages(str(pdf_path))
#     documents.extend(extracted_pages)

# print(f"\nTotal extracted pages: {len(documents)}")


# # ==========================================
# # 3. Split documents into chunks
# # ==========================================

# chunks = split_documents(documents)

# print(f"\nTotal Chunks: {len(chunks)}")


# # ==========================================
# # 4. Generate document embeddings
# # ==========================================

# document_vectors = embed_documents(chunks)

# print(f"\nDocument embeddings: {document_vectors.shape}")


# # ==========================================
# # 5. Create FAISS index
# # ==========================================

# dimension = document_vectors.shape[1]

# index = faiss.IndexFlatIP(dimension)

# index.add(document_vectors)

# print("\nFAISS INDEX CREATED")
# print(f"Total Vectors Stored: {index.ntotal}")


# # ==========================================
# # 6. Test document retrieval
# # ==========================================

# query = "What are the symptoms of kidney cancer?"
# results = retrieve_documents(
#     query=query,
#     index=index,
#     chunks=chunks,
#     top_k=5,
#     min_score=0.85
# )


# # ==========================================
# # 7. Display retrieved results
# # ==========================================

# print("\n" + "=" * 50)
# print("RETRIEVAL RESULTS")
# print("=" * 50)

# if not results:
#     print("\nNo relevant documents found.")

# else:
#     for rank, result in enumerate(results, start=1):

#         print(f"\nRank: {rank}")
#         print(f"Score: {result['score']:.4f}")
#         print(f"Source: {result['source']}")
#         print(f"Page: {result['page']}")
#         print(f"Category: {result['category']}")
#         print(f"Content: {result['content'][:300]}")

#         print("-" * 50)


import faiss
import pickle

from pathlib import Path
from src.retriever import retrieve_documents


# 1. Define paths
VECTOR_STORE_PATH = Path("vector_store")


# 2. Load FAISS index
index = faiss.read_index(
    str(VECTOR_STORE_PATH / "medical.index")
)

print(f"FAISS index loaded: {index.ntotal} vectors")


# 3. Load document chunks
with open(VECTOR_STORE_PATH / "chunks.pkl", "rb") as file:
    chunks = pickle.load(file)

print(f"Document chunks loaded: {len(chunks)}")


# 4. Get user query
# query = input("\nEnter your question: ")
query = "What foods should people with diabetes eat?"
# query = "diabetes mein kya khana chahiye?"
# 5. Retrieve relevant documents
results = retrieve_documents(
    query=query,
    index=index,
    chunks=chunks,
    top_k=5,
    min_score=0.0
)


# 6. Display results
print("\nRETRIEVAL RESULTS")

if not results:
    print("No relevant documents found.")

else:
    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Category: {result['category']}")
        print(f"Content:\n{result['content']}")
        print("-" * 60)