import faiss
import pickle
import time
from functools import lru_cache
from pathlib import Path
from src.retriever import (
    create_bm25_index,
    semantic_search,
    keyword_search,
    reciprocal_rank_fusion,
)
from src.safety import check_emergency
from src.llm import generate_response
from src.database import (
    save_message,
    get_conversation_history,
)

# setting the lowest accepted score (tune it using evaluate_metrics.py)
MIN_SCORE = 0.82


# Loading the saved FAISS index and document chunks
@lru_cache(maxsize=1)
def load_vector_store():
    project_root = Path(__file__).resolve().parent.parent
    vector_store_path = project_root / "vector_store"

    index_path = vector_store_path / "medical.index"
    chunks_path = vector_store_path / "chunks.pkl"

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Document chunks not found: {chunks_path}"
        )

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "rb") as file:
        chunks = pickle.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and document chunks do not match."
        )

    return index, chunks


# building the BM25 index only once
@lru_cache(maxsize=1)
def load_bm25_index():
    index, chunks = load_vector_store()
    return create_bm25_index(chunks)


# Retrieving relevant medical context
def get_relevant_context(query, index, chunks, min_score=MIN_SCORE):
    # searching by meaning
    semantic_results = semantic_search(query, index, chunks, top_k=10)

    # rejecting the question if even the best match is weak
    if not semantic_results or semantic_results[0]["score"] < min_score:
        return []

    # searching by keywords
    keyword_results = keyword_search(query, load_bm25_index(), chunks, top_k=10)

    # combining both results
    return reciprocal_rank_fusion(semantic_results, keyword_results, top_k=5)


# Formatting retrieved chunks for the language model
def format_context(results):
    context_parts = []

    for result in results:
        context_parts.append(
            f"""
                Source: {result['source']}
                Page: {result['page']}
                Category: {result['category']}

                Content:
                {result['content']}
                """
        )

    return "\n-------------------------\n".join(context_parts).strip()



# Constructing a prompt grounded in retrieved medical documents
def create_prompt(query, context, history):
    return f"""You are a medical information assistant.

    Answer the user's question using ONLY the provided medical context.

    MEDICAL ACCURACY:
    - Use only facts available in the medical context.
    - Never invent medical facts or recommendations.
    - Preserve quantities, frequencies, measurements, and recommendations exactly.
    - Do not diagnose diseases or prescribe treatments.
    - If context is insufficient, say:
    "I could not find sufficient information in the available medical documents."

    LANGUAGE:
    - Answer in the same language as the original question.
    - For Roman Urdu, use natural Pakistani Roman Urdu in Latin script only.
    - Never use Hindi or Devanagari.
    - Keep appropriate medical terms in English.
    - For English questions, answer in English.
    - Use simple, clear language.

    CONVERSATION HISTORY:
    Use history only to understand follow-up questions. It is not medical evidence.

    Do not generate citations or page numbers. Sources are displayed separately.

    Previous Conversation:
    {history}

    Medical Context:
    {context}

    Original User Question:
    {query}

    Answer:
    """

# Generating the final medical answer
def generate_answer(prompt):
    return generate_response(prompt)

# Classifying questions and rewriting medical queries in one LLM call
def classify_and_rewrite_query(query, history):
    prompt = f"""
    You are a multilingual medical query classifier and rewriter.

    CLASSIFICATION:

    CONVERSATION:
    - Questions about previous messages.
    - Questions asking what the user previously asked.
    - Questions asking what the assistant previously answered.
    - Requests to summarize the conversation.

    MEDICAL:
    - Questions asking for medical information.
    - Medical follow-up questions.
    - Questions referring to previously discussed medical topics.
    - Any other question is MEDICAL, even if it is not about health.
    - Use CONVERSATION only when the user asks about earlier messages.

    QUERY REWRITING:

    For MEDICAL questions:
    - Translate Roman Urdu into clear, natural English.
    - Translate other non-English languages into English.
    - Keep English questions in English.
    - Resolve follow-up references using conversation history.
    - Rewrite the question as a standalone search query.
    - Preserve the original meaning and intent.
    - Never broaden or change the user's specific question.
    - Preserve the exact subject, such as food, symptoms, treatment, or prevention.
    - If the user asks what to eat, the rewritten query must remain about food and diet.
    - Do not add medical facts.
    - Do not answer the question.

    OUTPUT FORMAT:
    Return EXACTLY these two lines:
    TYPE: CONVERSATION or MEDICAL
    QUERY: English search query

    For CONVERSATION questions, QUERY can contain the original question.

    Conversation History:
    {history}

    Latest Question:
    {query}
    """

    result = generate_response(prompt).strip().splitlines()

    question_type = "MEDICAL"
    search_query = query

    for line in result:
        line = line.strip()

        if line.startswith("TYPE:"):
            value = line.replace("TYPE:", "", 1).strip().upper()

            if value in ("CONVERSATION", "MEDICAL"):
                question_type = value

        elif line.startswith("QUERY:"):
            value = line.replace("QUERY:", "", 1).strip()

            if value:
                search_query = value

    return question_type, search_query
# Answering questions about previous conversation messages
def answer_from_history(query, history):
    prompt = f"""
        You are a conversation assistant.

        Answer the user's question using ONLY the conversation
        history below.

        Rules:
        - Do not invent previous messages.
        - Do not add new medical information.
        - If the requested information is not in the history,say that you cannot find it.
        - Keep the answer concise.
        - If the question is not about this conversation, reply exactly:
            "I could not find sufficient information in the available medical documents."

        Conversation History:
        {history}

        Current Question:
        {query}

        Answer:
        """

    return generate_response(prompt).strip()

# Building readable conversation history from database records
def format_history(previous_messages):
    history_parts = []

    for message in previous_messages:
        message_id, role, content, created_at = message

        history_parts.append(
            f"{role}: {content}"
        )

    return "\n".join(history_parts)


# Processing a user question through the complete RAG pipeline
def ask_question(query, user_id, conversation_id):
    query = query.strip()
    total_start = time.perf_counter()

    if not query:
        raise ValueError("Question cannot be empty.")

    if conversation_id is None:
        raise ValueError("A valid conversation ID is required.")

    # Loading conversation history before saving the current question
    previous_messages = get_conversation_history(
        conversation_id
    )

    history = format_history(previous_messages)

    # Saving the user's question
    save_message(
        conversation_id=conversation_id,
        role="user",
        content=query,
    )

    # checking for emergency before anything else
    emergency_reply = check_emergency(query)

    if emergency_reply:
        save_message(
            conversation_id=conversation_id,
            role="assistant",
            content=emergency_reply,
        )

        return {
            "answer": emergency_reply,
            "sources": [],
        }

    classification_start = time.perf_counter()
    # Classifying the question and rewriting it in one LLM call
    question_type, search_query = classify_and_rewrite_query(
        query,
        history,
    )
    print(
    f"Classification + rewriting: "
    f"{time.perf_counter() - classification_start:.2f}s"
    )

    # Handling questions about previous conversation messages
    if question_type == "CONVERSATION":
        answer = answer_from_history(query, history)

        save_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
        )

        return {
            "answer": answer,
            "sources": [],
        }

    print("\nOriginal Query:", query)
    print("Rewritten Query:", search_query)

    # Retrieving relevant medical document chunks
    retrieval_start = time.perf_counter()

    index, chunks = load_vector_store()

    results = get_relevant_context(
        search_query,
        index,
        chunks,
    )

    print(
        f"Vector loading + retrieval time: "
        f"{time.perf_counter() - retrieval_start:.2f}s"
    )

    # Returning a safe response when relevant context is unavailable
    if not results:
        answer = (
            "I could not find sufficient information "
            "in the available medical documents."
        )

        save_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
        )

        return {
            "answer": answer,
            "sources": [],
        }

    # Generating an answer using retrieved medical context
    context = format_context(results)

    prompt = create_prompt(
        query=query,
        context=context,
        history=history,
    )

    answer = generate_answer(prompt)

    # Saving the assistant's response
    save_message(
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
    )

    # hiding sources when no answer is found
    sources = extract_sources(results)

    if "could not find sufficient information" in answer.lower():
        sources = []

    return {
        "answer": answer,
        "sources": sources,
    }

# Extracting unique document references for the Streamlit interface
def extract_sources(results):
    sources = []

    for result in results:
        source = {
            "source": result["source"],
            "page": result["page"],
            "category": result["category"],
        }

        if source not in sources:
            sources.append(source)

    return sources