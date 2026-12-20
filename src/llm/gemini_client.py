import os
from typing import Optional
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-2.5-flash"


class GeminiConfigError(RuntimeError):
    """Dilempar jika konfigurasi API key atau klien Gemini tidak tersedia."""


def get_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise GeminiConfigError(
            "GEMINI_API_KEY belum diatur. Set di environment variable atau file .env lokal."
        )
    return genai.Client(api_key=resolved_key)


def call_gemini(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.4,
    api_key: Optional[str] = None,
) -> str:
    """
    Mengirim prompt ke Gemini API dan mengembalikan teks mentah (JSON)
    untuk divalidasi oleh src/llm/moderator.py.
    """
    client = get_gemini_client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=temperature,
        ),
    )
    return (response.text or "").strip()