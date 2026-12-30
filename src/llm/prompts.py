from dataclasses import dataclass
from typing import Dict

VALID_EVENTS = {
    "START_CHASE",
    "START_EVADE",
    "LOST_PLAYER",
    "CATCH_PLAYER",
    "PLAYER_WIN",
    "TIME_UP",
}

VALID_EXPRESSIONS = ("agresif", "panik", "bingung", "sportif")

SYSTEM_PROMPT = (
    "NPC penjaga labirin 2D berbahasa Indonesia. Balas HANYA JSON valid "
    "(tanpa markdown): 1 kalimat pendek (maks 2 kalimat, <=180 karakter), "
    "ramah/sportif, tanpa kata kasar/SARA, tanpa koordinat (x,y) atau klaim palsu."
)

EVENT_GUIDANCE: Dict[str, str] = {
    "START_CHASE": "Mulai mengejar tegas dan sportif.",
    "START_EVADE": "Kena power-up (K=10); panik dan cari jalur kabur.",
    "LOST_PLAYER": "Kehilangan jejak; sisir koridor terdekat.",
    "CATCH_PLAYER": "Menangkap pemain; penutup singkat dan sportif.",
    "PLAYER_WIN": "Pemain keluar; apresiasi singkat dan sportif.",
    "TIME_UP": "Waktu habis; penutup singkat.",
}


@dataclass(frozen=True)
class DialogueContext:
    event_type: str
    mode: str
    planner: str
    dist: int
    k_power: int
    ticks: int


def build_user_prompt(ctx: DialogueContext) -> str:
    event = ctx.event_type if ctx.event_type in VALID_EVENTS else "START_CHASE"
    guidance = EVENT_GUIDANCE.get(event, "Reaksi singkat sesuai situasi.")
    return (
        f"event={event} | mode={ctx.mode} | planner={ctx.planner} | "
        f"dist={ctx.dist} | k_power={ctx.k_power} | tick={ctx.ticks}\n"
        f"arah={guidance}\n"
        'json={"dialog":"...","ekspresi":"agresif|panik|bingung|sportif"}'
    )


def build_user_prompt_legacy(event_type: str, mode: str, dist: int, k_power: int) -> str:
    """Wrapper kompatibilitas jika pemanggil lama belum memakai DialogueContext."""
    ctx = DialogueContext(
        event_type=event_type,
        mode=mode,
        planner="ASTAR",
        dist=dist,
        k_power=k_power,
        ticks=0,
    )
    return build_user_prompt(ctx)