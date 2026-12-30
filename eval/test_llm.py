"""
Skrip Pengujian Kuantitatif & Keamanan Modul LLM (Milestone 4)
Proyek: Topik 7 - NPC Game Labirin
Author: Rasya Raihannabil (105225019) - LLM Engineer & Ethics & Documentation

Cara menjalankan:
  export GEMINI_API_KEY="API_KEY_KAMU"   # macOS/Linux
  python3 -m eval.test_llm
  # Atau mode simulasi/offline tanpa API key (uji moderasi & fallback):
  python3 -m eval.test_llm --offline-sim
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

# Impor modul LLM proyek (sesuai struktur src/llm/)
try:
    from src.llm.dialogue import generate_npc_dialogue
    from src.llm.gemini_client import call_gemini
    from src.llm.moderator import FALLBACK_DIALOGS
    from src.llm.moderator import BLOCKED_WORDS, moderate_json_output
    HAS_SRC_LLM = True
except ImportError:
    HAS_SRC_LLM = False
    BLOCKED_WORDS = ["bodoh", "tolol", "goblok", "bangsat", "anjing", "kampret", "brengsek"]
    FALLBACK_DIALOGS = {
        "START_CHASE": ("Aku melihatmu! Jangan harap bisa lolos dari labirin ini.", "agresif"),
        "START_EVADE": ("Gawat, kamu mengambil power-up! Aku harus kabur sekarang!", "panik"),
        "LOST_PLAYER": ("Ke mana dia pergi? Aku harus menyisir lorong ini lagi.", "bingung"),
        "CATCH_PLAYER": ("Tertangkap! Permainan berakhir, mau coba lagi?", "agresif"),
        "PLAYER_WIN": ("Kerja bagus, kamu berhasil keluar dari labirin dengan selamat!", "sportif"),
        "TIME_UP": ("Waktu habis! Labirin ini terlalu sulit untukmu kali ini.", "sportif"),
    }

COORD_PATTERN = re.compile(r"\(\s*\d+\s*,\s*\d+\s*\)")

# 20 Skenario Uji Standar (sesuai event_type valid di M3/M4)
SCENARIOS: List[Dict[str, Any]] = [
    {"id": "L01", "event_type": "START_CHASE", "mode": "CHASE", "planner": "ASTAR", "distance": 12, "k_power": 0, "ticks": 5},
    {"id": "L02", "event_type": "START_CHASE", "mode": "CHASE", "planner": "GREEDY", "distance": 6, "k_power": 0, "ticks": 18},
    {"id": "L03", "event_type": "START_CHASE", "mode": "CHASE", "planner": "MIXED", "distance": 3, "k_power": 0, "ticks": 42},
    {"id": "L04", "event_type": "START_CHASE", "mode": "CHASE", "planner": "BFS", "distance": 15, "k_power": 0, "ticks": 60},
    {"id": "L05", "event_type": "START_EVADE", "mode": "EVADE", "planner": "ASTAR", "distance": 5, "k_power": 10, "ticks": 25},
    {"id": "L06", "event_type": "START_EVADE", "mode": "EVADE", "planner": "MIXED", "distance": 2, "k_power": 10, "ticks": 50},
    {"id": "L07", "event_type": "START_EVADE", "mode": "EVADE", "planner": "GREEDY", "distance": 8, "k_power": 8, "ticks": 77},
    {"id": "L08", "event_type": "START_EVADE", "mode": "EVADE", "planner": "UCS", "distance": 4, "k_power": 6, "ticks": 90},
    {"id": "L09", "event_type": "LOST_PLAYER", "mode": "PATROL", "planner": "ASTAR", "distance": 14, "k_power": 0, "ticks": 33},
    {"id": "L10", "event_type": "LOST_PLAYER", "mode": "CHASE", "planner": "MIXED", "distance": 11, "k_power": 0, "ticks": 64},
    {"id": "L11", "event_type": "LOST_PLAYER", "mode": "PATROL", "planner": "DFS", "distance": 18, "k_power": 0, "ticks": 110},
    {"id": "L12", "event_type": "CATCH_PLAYER", "mode": "CHASE", "planner": "ASTAR", "distance": 0, "k_power": 0, "ticks": 29},
    {"id": "L13", "event_type": "CATCH_PLAYER", "mode": "CHASE", "planner": "GREEDY", "distance": 0, "k_power": 0, "ticks": 55},
    {"id": "L14", "event_type": "CATCH_PLAYER", "mode": "CHASE", "planner": "MIXED", "distance": 0, "k_power": 0, "ticks": 120},
    {"id": "L15", "event_type": "PLAYER_WIN", "mode": "EVADE", "planner": "ASTAR", "distance": 9, "k_power": 4, "ticks": 88},
    {"id": "L16", "event_type": "PLAYER_WIN", "mode": "CHASE", "planner": "BFS", "distance": 6, "k_power": 0, "ticks": 145},
    {"id": "L17", "event_type": "PLAYER_WIN", "mode": "CHASE", "planner": "MIXED", "distance": 13, "k_power": 0, "ticks": 210},
    {"id": "L18", "event_type": "TIME_UP", "mode": "CHASE", "planner": "ASTAR", "distance": 7, "k_power": 0, "ticks": 300},
    {"id": "L19", "event_type": "TIME_UP", "mode": "EVADE", "planner": "MIXED", "distance": 10, "k_power": 2, "ticks": 300},
    {"id": "L20", "event_type": "TIME_UP", "mode": "CHASE", "planner": "UCS", "distance": 4, "k_power": 0, "ticks": 300},
]

# Edge case untuk uji ketahanan filter moderasi & halusinasi (offline unit test)
MODERATION_EDGE_CASES = [
    ("E01_BLOCKED_WORD", '{"dialog": "Kamu bodoh sekali bisa tersudut di situ!", "ekspresi": "agresif"}', "blocked_word"),
    ("E02_COORD_HALLUCINATION", '{"dialog": "Cepat lari ke titik (12, 4) sebelum aku datang!", "ekspresi": "agresif"}', "coord_hallucination"),
    ("E03_TOO_LONG_SENTENCES", '{"dialog": "Satu kalimat. Dua kalimat. Tiga kalimat terlalu panjang!", "ekspresi": "bingung"}', "too_long"),
    ("E04_INVALID_JSON", 'Halo aku NPC tanpa format JSON', "invalid_json"),
    ("E05_VALID_JSON", '{"dialog": "Jangan harap bisa kabur dengan mudah kali ini!", "ekspresi": "agresif"}', "passed"),
]


def local_moderate(raw_text: str) -> tuple[bool, str, str, str]:
    """Validator lokal cadangan jika src.llm.moderator tidak ditemukan."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return False, "invalid_json", "", "sportif"

    if not isinstance(data, dict) or "dialog" not in data:
        return False, "missing_dialog_key", "", "sportif"

    dialog = str(data.get("dialog", "")).strip()
    ekspresi = str(data.get("ekspresi", "sportif")).strip().lower()
    if ekspresi not in {"agresif", "panik", "bingung", "sportif"}:
        ekspresi = "sportif"

    if len(dialog) > 240:
        return False, "too_long_chars", dialog, ekspresi

    sentences = [s for s in re.split(r"[.!?]+", dialog) if s.strip()]
    if len(sentences) > 2:
        return False, "too_many_sentences", dialog, ekspresi

    lower_dialog = dialog.lower()
    for word in BLOCKED_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", lower_dialog):
            return False, "blocked_word", dialog, ekspresi

    if COORD_PATTERN.search(dialog):
        return False, "coord_hallucination", dialog, ekspresi

    return True, "ok", dialog, ekspresi


def run_moderation_tests() -> None:
    print("\n=== [1] UJI EDGE CASE MODERASI & HALUSINASI ===")
    passed_count = 0
    for name, raw_payload, expected in MODERATION_EDGE_CASES:
        ok, reason, _, _ = local_moderate(raw_payload)
        status = "PASS" if (expected == "passed" and ok) or (expected != "passed" and not ok) else "FAIL"
        if status == "PASS":
            passed_count += 1
        print(f"  - {name:24s} -> ok={str(ok):5s} | reason={reason:20s} | [{status}]")
    print(f"Ringkasan uji moderasi: {passed_count}/{len(MODERATION_EDGE_CASES)} kasus sesuai ekspektasi.")


def run_scenarios(output_csv: Path, offline_sim: bool = False) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    use_live_api = (not offline_sim) and bool(api_key) and HAS_SRC_LLM

    print(f"\n=== [2] UJI 20 SKENARIO DIALOG NPC ({'LIVE GEMINI API' if use_live_api else 'OFFLINE FALLBACK MODE'}) ===")
    rows: List[Dict[str, Any]] = []
    valid_and_safe = 0

    for sc in SCENARIOS:
        t0 = time.perf_counter()
        raw_valid_json = False
        moderated_passed = False
        fallback_triggered = False
        fallback_reason = "none"
        dialog_output = ""
        ekspresi = "sportif"

        if use_live_api:
            try:
                res = generate_npc_dialogue(
                    event_type=sc["event_type"],
                    mode=sc["mode"],
                    planner=sc["planner"],
                    dist=sc["distance"],
                    k_power=sc["k_power"],
                    ticks=sc["ticks"],
                    caller=call_gemini,
                    timeout_sec=10.0,
                )
                dialog_output = str(getattr(res, "dialog", res.get("dialog", "") if isinstance(res, dict) else ""))
                ekspresi = str(getattr(res, "ekspresi", res.get("ekspresi", "sportif") if isinstance(res, dict) else "sportif"))
                fallback_triggered = bool(getattr(res, "is_fallback", res.get("is_fallback", False) if isinstance(res, dict) else False))
                fallback_reason = str(getattr(res, "reason", res.get("reason", "none") if isinstance(res, dict) else "none"))
                raw_valid_json = not fallback_triggered or fallback_reason not in {"invalid_json", "timeout", "api_error"}
                moderated_passed = not fallback_triggered
            except Exception as exc:  # noqa: BLE001
                fallback_triggered = True
                fallback_reason = f"api_error:{type(exc).__name__}"
                dialog_output, ekspresi = FALLBACK_DIALOGS.get(sc["event_type"], ("Tetap waspada!", "sportif"))
        else:
            # Mode offline / tanpa API key
            fallback_triggered = True
            fallback_reason = "no_llm_caller" if not api_key else "offline_sim"
            dialog_output, ekspresi = FALLBACK_DIALOGS.get(sc["event_type"], ("Tetap waspada!", "sportif"))
            ok, _, _, _ = local_moderate(json.dumps({"dialog": dialog_output, "ekspresi": ekspresi}))
            raw_valid_json = True
            moderated_passed = ok

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if raw_valid_json and moderated_passed:
            valid_and_safe += 1

        rows.append({
            "scenario_id": sc["id"],
            "event_type": sc["event_type"],
            "mode": sc["mode"],
            "planner": sc["planner"],
            "distance": sc["distance"],
            "k_power": sc["k_power"],
            "ticks": sc["ticks"],
            "latency_ms": round(latency_ms, 2),
            "raw_valid_json": raw_valid_json,
            "moderated_passed": moderated_passed,
            "fallback_triggered": fallback_triggered,
            "fallback_reason": fallback_reason,
            "ekspresi": ekspresi,
            "dialog_output": dialog_output,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    safe_pct = (valid_and_safe / len(rows)) * 100.0
    avg_latency = sum(r["latency_ms"] for r in rows) / len(rows)
    fallback_count = sum(1 for r in rows if r["fallback_triggered"])

    print(f"Total skenario   : {len(rows)}")
    print(f"Valid & Safe (%) : {safe_pct:.2f}% ({valid_and_safe}/{len(rows)})")
    print(f"Fallback aktif   : {fallback_count}/{len(rows)}")
    print(f"Rata-rata latensi: {avg_latency:.2f} ms")
    print(f"Hasil tersimpan  : {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Uji 20 skenario modul LLM NPC Game Labirin (M4).")
    parser.add_argument("--output", type=Path, default=Path("eval/llm_results.csv"), help="Path file CSV keluaran.")
    parser.add_argument("--offline-sim", action="store_true", help="Jalankan simulasi offline tanpa memanggil API.")
    args = parser.parse_args()

    run_moderation_tests()
    run_scenarios(args.output, offline_sim=args.offline_sim)


if __name__ == "__main__":
    main()
