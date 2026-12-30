import os
import random
import time
from typing import Optional
from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_MS = 10000
MIN_TIMEOUT_MS = 10000
DEFAULT_MAX_RETRIES = 1
DEFAULT_BACKOFF_BASE_SEC = 0.35


class GeminiConfigError(RuntimeError):
    """Dilempar jika konfigurasi API key atau klien Gemini tidak tersedia."""


def _resolve_timeout_ms() -> Optional[int]:
    raw = os.environ.get("GEMINI_TIMEOUT_MS", "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_MS
    try:
        value = int(raw)
        if value <= 0:
            return None
        return max(value, MIN_TIMEOUT_MS)
    except ValueError:
        return DEFAULT_TIMEOUT_MS


def _resolve_model(model: Optional[str] = None) -> str:
    candidate = (
        model
        or os.environ.get("GEMINI_MODEL")
        or DEFAULT_MODEL
    ).strip()
    return candidate or DEFAULT_MODEL


def _resolve_temperature(temperature: float) -> float:
    raw = os.environ.get("GEMINI_TEMPERATURE", "").strip()
    if not raw:
        return temperature
    try:
        return float(raw)
    except ValueError:
        return temperature


def _resolve_max_retries() -> int:
    raw = os.environ.get("GEMINI_MAX_RETRIES", "").strip()
    if not raw:
        return DEFAULT_MAX_RETRIES
    try:
        return max(0, min(int(raw), 3))
    except ValueError:
        return DEFAULT_MAX_RETRIES


def _resolve_max_output_tokens() -> Optional[int]:
    raw = os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "").strip()
    if not raw:
        return 160
    try:
        value = int(raw)
        return value if value > 0 else None
    except ValueError:
        return 160


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    retry_markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "too many requests",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline",
        "timeout",
        "timed out",
        "connection",
        "reset",
    )
    return any(marker in msg for marker in retry_markers)


def get_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise GeminiConfigError(
            "GEMINI_API_KEY belum diatur. Set di environment variable atau file .env lokal."
        )

    timeout_ms = _resolve_timeout_ms()
    if timeout_ms is not None:
        http_options = types.HttpOptions(timeout=timeout_ms)
        return genai.Client(api_key=resolved_key, http_options=http_options)
    return genai.Client(api_key=resolved_key)


def call_gemini(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.4,
    api_key: Optional[str] = None,
) -> str:
    """
    Mengirim prompt ke Gemini API dan mengembalikan teks mentah (JSON)
    untuk divalidasi oleh src/llm/moderator.py.
    """
    resolved_model = _resolve_model(model)
    resolved_temp = _resolve_temperature(temperature)
    max_retries = _resolve_max_retries()
    max_tokens = _resolve_max_output_tokens()

    client = get_gemini_client(api_key=api_key)
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        temperature=resolved_temp,
        max_output_tokens=max_tokens,
    )

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=resolved_model,
                contents=user_prompt,
                config=config,
            )
            return (response.text or "").strip()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            sleep_sec = DEFAULT_BACKOFF_BASE_SEC * (2**attempt) + random.uniform(0.05, 0.25)
            time.sleep(sleep_sec)

    assert last_exc is not None
    raise last_exc