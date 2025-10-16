import os
from typing import Optional

from .openai_client import get_openai_client

DEFAULT_TRANSLATION_MODEL = os.getenv("OPENAI_TRANSLATION_MODEL", "gpt-4o-mini")


def translate_text(text: str, target_language: str, *, model: Optional[str] = None) -> str:
    stripped_text = text.strip()
    if not stripped_text:
        return ""

    client = get_openai_client()
    translation_prompt = (
        f"Translate the following text into {target_language}. "
        "Respond with only the translated text, keeping names and technical terms precise."
    )

    response = client.chat.completions.create(
        model=model or DEFAULT_TRANSLATION_MODEL,
        messages=[
            {"role": "system", "content": "You are a professional interpreter for live multilingual conversations."},
            {"role": "user", "content": f"{translation_prompt}\n\n{stripped_text}"},
        ],
        temperature=0.2,
    )

    choice = response.choices[0].message.content if response.choices else ""
    return (choice or "").strip()
