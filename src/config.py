# for loading environment variables and API key. 

import os

from dotenv import load_dotenv


# Loading environment variables
load_dotenv()


def get_setting(name: str, default=None):
    # Checking environment variables first
    value = os.getenv(name)

    if value:
        return value

    # Reading Streamlit Cloud secrets
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


# Loading application credentials
OPENROUTER_API_KEY = get_setting("OP_API_KEY")

DB_HOST = get_setting("DB_HOST")
DB_PORT = get_setting("DB_PORT", "5432")
DB_NAME = get_setting("DB_NAME")
DB_USER = get_setting("DB_USER")
DB_PASSWORD = get_setting("DB_PASSWORD")
DB_SSLMODE = get_setting("DB_SSLMODE", "require")


def validate_llm_config():
    # Validating LLM credentials
    if not OPENROUTER_API_KEY:
        raise ValueError("OP_API_KEY is missing.")


def validate_database_config():
    # Checking required database settings
    required = {
        "DB_HOST": DB_HOST,
        "DB_PORT": DB_PORT,
        "DB_NAME": DB_NAME,
        "DB_USER": DB_USER,
        "DB_PASSWORD": DB_PASSWORD,
    }

    missing = [
        key for key, value in required.items()
        if not value
    ]

    if missing:
        raise ValueError(
            f"Missing database settings: {', '.join(missing)}"
        )
