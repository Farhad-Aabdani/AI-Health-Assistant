from src.rag_pipeline import ask_question
from src.database import (
    create_user,
    login_user,
    create_conversation,
    delete_conversation,
)


def test_rag_pipeline():

    user_id = None
    conversation_id = None

    try:
        # 1. Create or retrieve test user
        user_id = create_user("rag_pipeline_test_user", "test123") or login_user("rag_pipeline_test_user", "test123")
        print("Test user ID:", user_id)

        # 2. Create test conversation
        conversation_id = create_conversation(
            user_id=user_id,
            title="RAG Pipeline Testing",
        )
        print("Conversation ID:", conversation_id)

        # 3. Ask a medical question
        query = "What foods should people with diabetes eat?"

        print("\n========== USER QUESTION ==========")
        print(query)

        # 4. Execute complete RAG pipeline
        result = ask_question(
            query=query,
            user_id=user_id,
            conversation_id=conversation_id,
        )

        # 5. Display generated answer
        print("\n========== GENERATED ANSWER ==========")
        print(result["answer"])

        # 6. Display retrieved sources
        print("\n========== RETRIEVED SOURCES ==========")

        if result["sources"]:
            for rank, source in enumerate(
                result["sources"], start=1
            ):
                print(f"\nSource {rank}")
                print("File:", source["source"])
                print("Page:", source["page"])
                print("Category:", source["category"])
        else:
            print("No sources returned.")

        print("\n========== RAG PIPELINE TEST COMPLETED ==========")

    except Exception as error:
        print("\nRAG PIPELINE TEST FAILED")
        print("Error:", error)
        raise

    finally:
        # 7. Clean up test conversation
        if conversation_id is not None:
            deleted = delete_conversation(conversation_id)
            print("\nTest conversation deleted:", deleted)


if __name__ == "__main__":
    test_rag_pipeline()
