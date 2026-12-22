import hashlib
import os

import psycopg

from src.config import (
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
    DB_SSLMODE,
    validate_database_config,
)


# Establishing a PostgreSQL connection
def get_db_connection():
    validate_database_config()

    return psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        sslmode=DB_SSLMODE,
        connect_timeout=10,
    )


# hashing the password with a salt
def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000).hex()


# Creating a new user
def create_user(username: str, password: str) -> int | None:
    username = username.strip()

    if not username or not password:
        raise ValueError("Username and password cannot be empty.")

    # making a random salt and saving it with the hash
    salt = os.urandom(16)
    password_hash = salt.hex() + ":" + hash_password(password, salt)

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO users (username, password_hash)
                VALUES (%s, %s)
                ON CONFLICT (username) DO NOTHING
                RETURNING user_id;
                """,
                (username, password_hash),
            )
            result = cursor.fetchone()

    # returning None if username is already taken
    return result[0] if result else None


# checking username and password
def login_user(username: str, password: str) -> int | None:
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT user_id, password_hash FROM users WHERE username = %s;",
                (username.strip(),),
            )
            result = cursor.fetchone()

    if not result or not result[1]:
        return None

    user_id, saved = result
    salt, saved_hash = saved.split(":")

    # comparing the hashes
    if hash_password(password, bytes.fromhex(salt)) == saved_hash:
        return user_id

    return None


# Retrieving a user by username
def get_user_by_username(username: str) -> int | None:
    username = username.strip()

    if not username:
        return None

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT user_id
                FROM users
                WHERE username = %s;
                """,
                (username,),
            )
            result = cursor.fetchone()

    return result[0] if result else None


# Creating a conversation for a user
def create_conversation(
    user_id: int,
    title: str = "New Conversation",
) -> int:
    if user_id <= 0:
        raise ValueError("Invalid user ID.")

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO conversations (user_id, title)
                VALUES (%s, %s)
                RETURNING conversation_id;
                """,
                (user_id, title.strip() or "New Conversation"),
            )
            conversation_id = cursor.fetchone()[0]

    return conversation_id


# Saving a user message
def save_message(
    conversation_id: int,
    role: str,
    content: str,
) -> int:
    if role not in {"user", "assistant"}:
        raise ValueError("Invalid message role.")

    if not content.strip():
        raise ValueError("Message content cannot be empty.")

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO messages (conversation_id, role, content)
                VALUES (%s, %s, %s)
                RETURNING message_id;
                """,
                (conversation_id, role, content),
            )
            message_id = cursor.fetchone()[0]

    return message_id


# Retrieving conversation messages in chronological order
def get_conversation_history(conversation_id: int) -> list:
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT message_id, role, content, created_at
                FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC, message_id ASC;
                """,
                (conversation_id,),
            )
            return cursor.fetchall()


# Deleting a conversation
def delete_conversation(conversation_id: int) -> bool:
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM conversations
                WHERE conversation_id = %s
                RETURNING conversation_id;
                """,
                (conversation_id,),
            )
            deleted = cursor.fetchone()

    return deleted is not None


# Retrieving all conversations belonging to a user
def get_user_conversations(user_id: int) -> list:
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT conversation_id, title, created_at
                FROM conversations
                WHERE user_id = %s
                ORDER BY created_at DESC;
                """,
                (user_id,),
            )
            return cursor.fetchall()


# Updating a conversation title
def update_conversation_title(
    conversation_id: int,
    title: str,
) -> bool:
    title = title.strip()

    if not title:
        raise ValueError("Title cannot be empty.")

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE conversations
                SET title = %s
                WHERE conversation_id = %s
                RETURNING conversation_id;
                """,
                (title, conversation_id),
            )
            updated = cursor.fetchone()

    return updated is not None
