from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from src.env.maze import Coord, MazeEnv

@dataclass
class PlanResult:
    action: str                        # Aksi 1 langkah pertama untuk NPC
    path: List[Coord] = field(default_factory=list)
    path_cost: int = 0
    nodes_expanded: int = 0
    elapsed_ms: float = 0.0
    timed_out: bool = False
    found: bool = False


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(
    came_from: Dict[Coord, Tuple[Optional[Coord], Optional[str]]],
    goal: Coord,
) -> Tuple[List[Coord], List[str]]:
    path: List[Coord] = []
    actions: List[str] = []
    cur: Optional[Coord] = goal
    while cur is not None:
        path.append(cur)
        parent, act = came_from[cur]
        if act is not None:
            actions.append(act)
        cur = parent
    path.reverse()
    actions.reverse()
    return path, actions


def get_evade_target(env: MazeEnv, npc_pos: Coord, player_pos: Coord) -> Coord:
    """Pilih sel valid terjauh dari pemain (berdasarkan jarak Manhattan)."""
    best_cell = npc_pos
    best_dist = manhattan(npc_pos, player_pos)
    for r in range(env.rows):
        for c in range(env.cols):
            cell = (r, c)
            if env.is_valid(cell):
                d = manhattan(cell, player_pos)
                if d > best_dist:
                    best_dist = d
                    best_cell = cell
    return best_cell


def fallback_action(env: MazeEnv, npc_pos: Coord, goal: Coord, maximize: bool = False) -> str:
    """Dipakai jika pencarian melebihi batas waktu (timeout) atau jalur buntu."""
    neighbors = env.get_neighbors(npc_pos)
    if not neighbors:
        return "STAY"
    key_fn = (lambda item: manhattan(item[1], goal))
    chosen = max(neighbors, key=key_fn) if maximize else min(neighbors, key=key_fn)
    return chosen[0]