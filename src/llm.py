from functools import lru_cache
from openrouter import OpenRouter
import time

from src.config import (
    OPENROUTER_API_KEY,
    validate_llm_config,
)


# Initializing and caching the OpenRouter client
@lru_cache(maxsize=1)
def get_client():
    validate_llm_config()
    return OpenRouter(
        api_key=OPENROUTER_API_KEY,
        timeout_ms=6000,
    )


# Sending the RAG prompt to the language model

def generate_response(prompt: str) -> str:
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_client()
    start_time = time.perf_counter()

    response = client.chat.send(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        stream=False,
    )

    print(
        f"OpenRouter API time: "
        f"{time.perf_counter() - start_time:.2f}s"
    )

    print("Actual model used:", response.model)
    print("Finish reason:", response.choices[0].finish_reason)
    print("Token usage:", response.usage)

    message = response.choices[0].message

    print("Message content:", repr(message.content))
    details = getattr(response.usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(details, "reasoning_tokens", 0) if details else 0

    print("Reasoning tokens:", reasoning_tokens)

    content = message.content

    if not content:
        raise RuntimeError("LLM returned an empty response.")

    return content.strip()
