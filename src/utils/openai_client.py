import os
from functools import lru_cache

from openai import OpenAI


class MissingAPIKeyError(RuntimeError):
    """Raised when OPENAI_API_KEY is not available."""


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY is not set. Provide it via environment or .env file.")
    return OpenAI(api_key=api_key)
