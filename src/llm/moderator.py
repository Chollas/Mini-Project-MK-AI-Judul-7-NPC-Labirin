import json
import re
from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

from src.llm.prompts import VALID_EVENTS, VALID_EXPRESSIONS

FALLBACK_DIALOGS: Dict[str, Tuple[str, str]] = {
    "START_CHASE": ("Aku melihatmu! Jangan harap bisa lolos dari labirin ini.", "agresif"),
    "START_EVADE": ("Gawat, kamu mengambil power-up! Aku harus kabur sekarang!", "panik"),
    "LOST_PLAYER": ("Ke mana perginya? Aku akan menyisir jalur lagi.", "bingung"),
    "CATCH_PLAYER": ("Tertangkap! Permainan berakhir, mau coba lagi?", "sportif"),
    "PLAYER_WIN": ("Kerja bagus, kamu berhasil keluar dari labirin dengan selamat!", "sportif"),
    "TIME_UP": ("Waktu habis! Labirin ini masih milikku.", "agresif"),
}

BLOCKED_WORDS: Set[str] = {
    "bodoh",
    "tolol",
    "goblok",
    "bangsat",
    "anjing",
    "kampret",
    "brengsek",
}

# Pola sederhana untuk mendeteksi halusinasi koordinat grid seperti "(3, 4)" atau "baris 12"
COORD_HALLUCINATION_RE = re.compile(r"\(\s*\d+\s*,\s*\d+\s*\)")


@dataclass(frozen=True)
class ModerationResult:
    ok: bool
    dialog: Optional[str]
    ekspresi: Optional[str]
    reason: str


def get_fallback(event_type: str) -> Tuple[str, str]:
    event = event_type if event_type in VALID_EVENTS else "START_CHASE"
    return FALLBACK_DIALOGS.get(
        event,
        ("Lanjut! Mari lihat siapa yang menguasai labirin.", "sportif"),
    )


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _count_sentences(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?]+", text) if p.strip()]
    return len(parts)


def moderate_json_detailed(
    raw_text: str,
    max_sentences: int = 2,
    max_chars: int = 240,
    blocked_words: Optional[Set[str]] = None,
) -> ModerationResult:
    """Validasi JSON, panjang kalimat, kata terlarang, dan halusinasi koordinat."""
    if not raw_text or not raw_text.strip():
        return ModerationResult(False, None, None, "empty_response")

    cleaned = _strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return ModerationResult(False, None, None, "invalid_json")

    if not isinstance(data, dict):
        return ModerationResult(False, None, None, "not_json_object")

    if "dialog" not in data:
        return ModerationResult(False, None, None, "missing_dialog_key")

    dialog = re.sub(r"\s+", " ", str(data.get("dialog", "")).strip())
    if not dialog:
        return ModerationResult(False, None, None, "empty_dialog")

    if len(dialog) > max_chars:
        return ModerationResult(False, None, None, "too_long")

    if _count_sentences(dialog) > max_sentences:
        return ModerationResult(False, None, None, "too_many_sentences")

    if COORD_HALLUCINATION_RE.search(dialog):
        return ModerationResult(False, None, None, "coord_hallucination")

    words = blocked_words if blocked_words is not None else BLOCKED_WORDS
    lowered = dialog.lower()
    for bad in words:
        if re.search(rf"\b{re.escape(bad.lower())}\b", lowered):
            return ModerationResult(False, None, None, f"blocked_word:{bad}")

    ekspresi = str(data.get("ekspresi", "sportif")).strip().lower()
    if ekspresi not in VALID_EXPRESSIONS:
        ekspresi = "sportif"

    return ModerationResult(True, dialog, ekspresi, "ok")


def moderate_json_output(raw_text: str) -> Tuple[bool, Optional[str], Optional[str], str]:
    """Wrapper tuple agar langsung kompatibel dengan src/llm/dialogue.py."""
    res = moderate_json_detailed(raw_text)
    return res.ok, res.dialog, res.ekspresi, res.reason