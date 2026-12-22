from src.database import (
    get_user_by_username,
    create_conversation,
    save_message,
    get_conversation_history,
    get_user_conversations,
    delete_conversation
)

# 1. Retrieve existing user
username = "sohail"

user_id = get_user_by_username(username)

if user_id is None:
    raise ValueError("User not found!")

print("User retrieved:", user_id)


# 2. Create conversation
conversation_id = create_conversation(
    user_id=user_id,
    title="Database Testing"
)

print("Conversation created:", conversation_id)


# 3. Save user message
user_message_id = save_message(
    conversation_id,
    "user",
    "What is diabetes?"
)

print("User message saved:", user_message_id)


# 4. Save assistant message
assistant_message_id = save_message(
    conversation_id,
    "assistant",
    "Diabetes is a condition related to blood glucose regulation."
)

print("Assistant message saved:", assistant_message_id)


# 5. Retrieve conversation history
history = get_conversation_history(conversation_id)

print("\n========== CONVERSATION HISTORY ==========")

for message in history:
    message_id, role, content, created_at = message

    print(f"\nMessage ID: {message_id}")
    print("Role:", role)
    print("Content:", content)
    print("Created at:", created_at)


# 6. Retrieve user's conversations
conversations = get_user_conversations(user_id)

print("\n========== USER CONVERSATIONS ==========")

for conversation in conversations:
    print(conversation)


# 7. Delete test conversation
deleted = delete_conversation(conversation_id)

print("\nConversation deleted:", deleted)


# 8. Verify cascading deletion
remaining_messages = get_conversation_history(conversation_id)

print("Remaining messages:", remaining_messages)