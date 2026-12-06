# Configuration file for loading environment variables and retrieving the Gemini API key. 
# keeping the configurartion separate from the main application logic enhances maintainability 
# and security.
import os
from dotenv import load_dotenv

# Loading environment variables from .env
load_dotenv()

# Retrieving Gemini API key
OPENROUTER_API_KEY = os.getenv("OP_API_KEY")

# Validating API key
if not OPENROUTER_API_KEY:
    raise ValueError("API key not found. Check your .env file.")
