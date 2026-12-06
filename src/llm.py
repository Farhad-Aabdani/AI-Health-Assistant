from openrouter import OpenRouter
from src.config import OPENROUTER_API_KEY

# initialize the Gemini client with the API key
client = OpenRouter(api_key = OPENROUTER_API_KEY)

def generate_response(prompt:str) -> str:
    """Send a prompt to Gemini and return its text response."""
    response = client.chat.send(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            stream=False
        )

    return response.choices[0].message.content