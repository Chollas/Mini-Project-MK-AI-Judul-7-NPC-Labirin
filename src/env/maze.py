from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

Coord = Tuple[int, int]  # (baris, kolom)

ACTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
    "STAY": (0, 0),
}

VALID_MAP_CHARS = {"#", ".", "S", "P", "T", "O", "E"}
POWER_UP_DURATION = 10  # K = 10 tick sesuai rancangan M1 & M2


@dataclass
class GameState:
    npc_pos: Coord
    player_pos: Coord
    mode: str = "CHASE"          # "CHASE" atau "EVADE"
    k_power: int = 0             # Sisa durasi power-up
    tokens_left: Set[Coord] = field(default_factory=set)
    power_ups_left: Set[Coord] = field(default_factory=set)
    ticks: int = 0
    done: bool = False
    winner: Optional[str] = None # "PLAYER", "NPC", atau None


class MazeEnv:
    def __init__(self, grid_lines: List[str], max_ticks: int = 300):
        self.raw_lines = [line.rstrip("\r\n") for line in grid_lines if line.strip()]
        if not self.raw_lines:
            raise ValueError("Peta kosong / tidak memiliki baris valid.")

        expected_cols = len(self.raw_lines[0])
        for idx, line in enumerate(self.raw_lines):
            if len(line) != expected_cols:
                raise ValueError(
                    f"Panjang baris ke-{idx} ({len(line)}) tidak sama dengan baris 0 ({expected_cols})."
                )

        self.rows = len(self.raw_lines)
        self.cols = expected_cols
        self.max_ticks = max_ticks

        self.walls: Set[Coord] = set()
        self.exit_pos: Optional[Coord] = None
        self.start_npc: Optional[Coord] = None
        self.start_player: Optional[Coord] = None
        self.init_tokens: Set[Coord] = set()
        self.init_power_ups: Set[Coord] = set()

        self._parse_map()
        assert self.start_npc is not None and self.start_player is not None
        self.state = self.reset()

    @classmethod
    def from_file(cls, filepath: str, max_ticks: int = 300) -> "MazeEnv":
        with open(filepath, "r", encoding="utf-8") as f:
            return cls(f.readlines(), max_ticks=max_ticks)

    def _parse_map(self) -> None:
        for r, row in enumerate(self.raw_lines):
            for c, ch in enumerate(row):
                if ch not in VALID_MAP_CHARS:
                    raise ValueError(f"Karakter peta tidak dikenal '{ch}' di ({r}, {c}).")
                pos = (r, c)
                if ch == "#":
                    self.walls.add(pos)
                elif ch == "S":
                    self.start_npc = pos
                elif ch == "P":
                    self.start_player = pos
                elif ch == "T":
                    self.init_tokens.add(pos)
                elif ch == "O":
                    self.init_power_ups.add(pos)
                elif ch == "E":
                    self.exit_pos = pos

        if self.start_npc is None or self.start_player is None:
            raise ValueError("Peta wajib memiliki posisi awal NPC ('S') dan pemain ('P').")
        if self.start_npc in self.walls or self.start_player in self.walls:
            raise ValueError("Posisi awal 'S' atau 'P' tidak boleh berada di dinding ('#').")

    def reset(self) -> GameState:
        assert self.start_npc is not None and self.start_player is not None
        self.state = GameState(
            npc_pos=self.start_npc,
            player_pos=self.start_player,
            mode="CHASE",
            k_power=0,
            tokens_left=set(self.init_tokens),
            power_ups_left=set(self.init_power_ups),
            ticks=0,
            done=False,
            winner=None,
        )
        return self.state

    def is_valid(self, pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols and pos not in self.walls

    def get_neighbors(self, pos: Coord) -> List[Tuple[str, Coord]]:
        """Dipakai oleh planner (A*, Greedy, BFS, DFS, UCS)."""
        neighbors = []
        for action, (dr, dc) in ACTIONS.items():
            if action == "STAY":
                continue
            nxt = (pos[0] + dr, pos[1] + dc)
            if self.is_valid(nxt):
                neighbors.append((action, nxt))
        return neighbors

    def step(self, player_action: str, npc_action: str) -> Tuple[GameState, Optional[str]]:
        """
        Menjalankan 1 tick permainan.
        Mengembalikan (state_terbaru, event_transisi_untuk_LLM).
        """
        if self.state.done:
            return self.state, None

        event: Optional[str] = None
        prev_mode = self.state.mode
        prev_player = self.state.player_pos

        # 1. Gerakkan pemain
        dr, dc = ACTIONS.get(player_action, (0, 0))
        next_player = (self.state.player_pos[0] + dr, self.state.player_pos[1] + dc)
        if self.is_valid(next_player):
            self.state.player_pos = next_player

        # 2. Gerakkan NPC
        ndr, ndc = ACTIONS.get(npc_action, (0, 0))
        next_npc = (self.state.npc_pos[0] + ndr, self.state.npc_pos[1] + ndc)
        if self.is_valid(next_npc):
            self.state.npc_pos = next_npc

        # 3. Cek token & power-up
        if self.state.player_pos in self.state.tokens_left:
            self.state.tokens_left.remove(self.state.player_pos)

        if self.state.player_pos in self.state.power_ups_left:
            self.state.power_ups_left.remove(self.state.player_pos)
            self.state.k_power = POWER_UP_DURATION
            self.state.mode = "EVADE"
        elif self.state.k_power > 0:
            self.state.k_power -= 1
            if self.state.k_power == 0:
                self.state.mode = "CHASE"

        # 4. Deteksi event transisi mode (pemicu LLM)
        if prev_mode != self.state.mode:
            event = "START_EVADE" if self.state.mode == "EVADE" else "START_CHASE"

        self.state.ticks += 1

        # 5. Cek kondisi menang / kalah
        if self.state.npc_pos == self.state.player_pos and self.state.mode == "CHASE":
            self.state.done = True
            self.state.winner = "NPC"
            event = "CATCH_PLAYER"
        elif (
            self.exit_pos is not None
            and self.state.player_pos == self.exit_pos
            and len(self.state.tokens_left) == 0
        ):
            self.state.done = True
            self.state.winner = "PLAYER"
            event = "PLAYER_WIN"
        elif self.state.ticks >= self.max_ticks:
            self.state.done = True
            self.state.winner = "NPC"
            event = "TIME_UP"
        elif (
            event is None
            and self.state.mode == "CHASE"
            and self.state.player_pos == prev_player
            and self.state.ticks % 25 == 0
        ):
            event = "LOST_PLAYER"

        return self.state, event