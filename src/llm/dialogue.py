from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import os
import time
from typing import Callable, Optional

from src.llm.moderator import get_fallback, moderate_json_detailed
from src.llm.prompts import (
    SYSTEM_PROMPT,
    DialogueContext,
    build_user_prompt,
)

LLMCaller = Callable[[str, str], str]

DEFAULT_TIMEOUT_SEC = 6.5


def _resolve_timeout_sec(timeout_sec: Optional[float]) -> float:
    if timeout_sec is not None and timeout_sec > 0:
        return float(timeout_sec)
    raw = os.environ.get("GEMINI_DIALOGUE_TIMEOUT_SEC", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    raw_ms = os.environ.get("GEMINI_TIMEOUT_MS", "").strip()
    if raw_ms:
        try:
            val_ms = float(raw_ms)
            if val_ms > 0:
                return val_ms / 1000.0
        except ValueError:
            pass
    return DEFAULT_TIMEOUT_SEC


@dataclass
class DialogueResult:
    dialog: str
    ekspresi: str
    source: str            # "llm" atau "fallback"
    reason: str            # "ok", "timeout", "api_error", "invalid_json", dll.
    latency_ms: float = 0.0
    event_type: str = "START_CHASE"


def generate_npc_dialogue(
    event_type: str,
    mode: str,
    dist: int,
    k_power: int,
    planner: str = "ASTAR",
    ticks: int = 0,
    caller: Optional[LLMCaller] = None,
    timeout_sec: Optional[float] = None,
    max_sentences: int = 2,
    max_chars: int = 240,
) -> DialogueResult:
    """
    Menghasilkan dialog NPC saat terjadi transisi situasi.
    Jika caller=None, timeout, gagal API, atau gagal moderasi, otomatis memakai fallback statis.
    """
    t0 = time.perf_counter()

    if caller is None:
        dialog, ekspresi = get_fallback(event_type)
        return DialogueResult(
            dialog=dialog,
            ekspresi=ekspresi,
            source="fallback",
            reason="no_llm_caller",
            latency_ms=(time.perf_counter() - t0) * 1000,
            event_type=event_type,
        )

    effective_timeout = _resolve_timeout_sec(timeout_sec)
    ctx = DialogueContext(
        event_type=event_type,
        mode=mode,
        planner=planner,
        dist=dist,
        k_power=k_power,
        ticks=ticks,
    )
    user_prompt = build_user_prompt(ctx)

    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(caller, SYSTEM_PROMPT, user_prompt)
    try:
        raw_output = future.result(timeout=effective_timeout)
    except FuturesTimeoutError:
        future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        dialog, ekspresi = get_fallback(event_type)
        return DialogueResult(
            dialog=dialog,
            ekspresi=ekspresi,
            source="fallback",
            reason="timeout",
            latency_ms=(time.perf_counter() - t0) * 1000,
            event_type=event_type,
        )
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        dialog, ekspresi = get_fallback(event_type)
        return DialogueResult(
            dialog=dialog,
            ekspresi=ekspresi,
            source="fallback",
            reason="api_error",
            latency_ms=(time.perf_counter() - t0) * 1000,
            event_type=event_type,
        )
    else:
        pool.shutdown(wait=False)

    mod = moderate_json_detailed(
        raw_output,
        max_sentences=max_sentences,
        max_chars=max_chars,
    )
    if not mod.ok or mod.dialog is None or mod.ekspresi is None:
        fb_dialog, fb_ekspresi = get_fallback(event_type)
        return DialogueResult(
            dialog=fb_dialog,
            ekspresi=fb_ekspresi,
            source="fallback",
            reason=mod.reason,
            latency_ms=(time.perf_counter() - t0) * 1000,
            event_type=event_type,
        )

    return DialogueResult(
        dialog=mod.dialog,
        ekspresi=mod.ekspresi,
        source="llm",
        reason=mod.reason,
        latency_ms=(time.perf_counter() - t0) * 1000,
        event_type=event_type,
    )