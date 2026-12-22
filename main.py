
import streamlit as st

from src.config import validate_llm_config
from src.database import (
    create_user,
    create_conversation,
    get_user_conversations,
    get_conversation_history,
    login_user,
    delete_conversation,
)
from src.rag_pipeline import ask_question


# Configuring the Streamlit application
st.set_page_config(
    page_title="AI Healthcare Assistant",
    page_icon="🩺",
    layout="wide",
)


# Initializing session state
def initialize_session():
    defaults = {
        "user_id": None,
        "username": None,
        "conversation_id": None,
        "messages": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# Loading messages from PostgreSQL
def load_messages(conversation_id: int):
    history = get_conversation_history(conversation_id)

    return [
        {"role": role, "content": content}
        for _, role, content, _ in history
    ]


# Starting a new conversation
def start_conversation(user_id: int):
    conversation_id = create_conversation(user_id)

    st.session_state.conversation_id = conversation_id
    st.session_state.messages = []


# Handling user login
def render_login():
    st.title("AI Healthcare Assistant")
    st.write("Login or create a new account.")

    with st.form("login_form"):
        username = st.text_input("Username").strip()
        password = st.text_input("Password", type="password")
        login = st.form_submit_button("Login")
        signup = st.form_submit_button("Sign up")

    if login or signup:
        if not username or not password:
            st.error("Please enter a username and password.")
            return

        try:
            # creating account or checking the password
            if signup:
                user_id = create_user(username, password)
                error_text = "This username is already taken."
            else:
                user_id = login_user(username, password)
                error_text = "Wrong username or password."

            if user_id is None:
                st.error(error_text)
                return

            st.session_state.user_id = user_id
            st.session_state.username = username
            st.rerun()

        except Exception as error:
            st.error(f"Unable to access the database: {error}")


# Displaying the conversation sidebar
def render_sidebar():
    st.sidebar.title("Conversations")
    st.sidebar.caption(st.session_state.username)

    if st.sidebar.button("New conversation"):
        start_conversation(st.session_state.user_id)
        st.rerun()

    conversations = get_user_conversations(
        st.session_state.user_id
    )

    # Displaying existing conversations
    for conversation_id, title, created_at in conversations:
        col1, col2 = st.sidebar.columns([4, 1])

        if col1.button(
            title,
            key=f"conversation_{conversation_id}",
            use_container_width=True,
        ):
            st.session_state.conversation_id = conversation_id
            st.session_state.messages = load_messages(conversation_id)
            st.rerun()

        # Removing a selected conversation
        if col2.button("×", key=f"delete_{conversation_id}"):
            delete_conversation(conversation_id)

            if st.session_state.conversation_id == conversation_id:
                st.session_state.conversation_id = None
                st.session_state.messages = []

            st.rerun()


# Displaying the chat interface
def render_chat():
    st.title("🩺 AI Healthcare Assistant")
    st.caption(
        "Ask questions using the available medical documents."
    )

    if st.session_state.conversation_id is None:
        start_conversation(st.session_state.user_id)

    # Rendering previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("Retrieved sources"):
                    for source in message["sources"]:
                        st.write(
                            f"**Document:** {source['source']}"
                        )
                        st.write(f"**Page:** {source['page']}")
                        st.write(f"**Category:** {source['category']}")

    query = st.chat_input("Ask your healthcare question...")

    if not query:
        return

    # Displaying the user's question
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    # Generating the assistant response
    with st.chat_message("assistant"):
        with st.spinner("Preparing your answer..."):
            try:
                response = ask_question(
                    query=query,
                    user_id=st.session_state.user_id,
                    conversation_id=st.session_state.conversation_id,
                )

                answer = response["answer"]
                sources = response["sources"]

                st.markdown(answer)

                # Displaying retrieved document sources
                if sources:
                    with st.expander("Retrieved sources"):
                        for source in sources:
                            st.write(
                                f"**Document:** {source['source']}"
                            )
                            st.write(f"**Page:** {source['page']}")
                            st.write(f"**Category:** {source['category']}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

            except Exception as error:
                st.error(f"Unable to generate an answer: {error}")


# Running the application
def main():
    initialize_session()

    try:
        validate_llm_config()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if st.session_state.user_id is None:
        render_login()
        return

    try:
        render_sidebar()
        render_chat()
    except Exception as error:
        st.error(f"Application error: {error}")


if __name__ == "__main__":
    main()
