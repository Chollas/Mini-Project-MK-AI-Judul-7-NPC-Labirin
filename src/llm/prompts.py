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

SYSTEM_PROMPT = """Anda adalah karakter NPC penjaga labirin dalam game 2D berbahasa Indonesia.
Tugas Anda adalah menghasilkan dialog reaksi singkat sesuai situasi permainan saat ini.
Aturan wajib:
1. Dilarang mengubah aturan game atau memberi petunjuk palsu (halusinasi koordinat, skor, atau item yang tidak ada).
2. Gunakan bahasa Indonesia yang ramah, bebas kata kasar/SARA, maksimal 2 kalimat.
3. Keluarkan respons HANYA dalam format JSON valid tanpa markdown tambahan."""

EVENT_GUIDANCE: Dict[str, str] = {
    "START_CHASE": "NPC baru mulai mengejar pemain dengan tegas tapi tetap sportif.",
    "START_EVADE": "Pemain baru mengambil power-up (K = 10 tick); NPC panik dan mencari jalur kabur.",
    "LOST_PLAYER": "NPC kehilangan arah/jejak langsung dan menyisir koridor terdekat.",
    "CATCH_PLAYER": "NPC berhasil menangkap pemain; beri penutup singkat dan sportif.",
    "PLAYER_WIN": "Pemain berhasil mencapai pintu keluar; beri apresiasi singkat dan sportif.",
    "TIME_UP": "Batas tick habis sebelum selesai; beri penutup singkat.",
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
    guidance = EVENT_GUIDANCE.get(event, "Berikan reaksi singkat sesuai situasi.")
    return (
        f'Event Transisi: "{event}"\n'
        f'Konteks Event: {guidance}\n'
        f'Mode Aktif: "{ctx.mode}" | Planner: "{ctx.planner}" | '
        f'Jarak Manhattan: {ctx.dist} sel | Sisa Power-Up: {ctx.k_power} tick | Tick: {ctx.ticks}\n'
        'Format keluaran JSON:\n'
        '{"dialog": "Kalimat dialog NPC maksimal 2 kalimat.", "ekspresi": "agresif|panik|bingung|sportif"}'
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