from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

from src.env.maze import MazeEnv
from src.planners.astar import plan_astar
from src.planners.base import PlanResult, manhattan
from src.planners.baseline import plan_bfs, plan_ucs
from src.planners.greedy import plan_greedy

PlannerFn = Callable[[MazeEnv, Tuple[int, int], Tuple[int, int], str, float], PlanResult]


class MixedPlannerState:
    def __init__(self, history_len: int = 6) -> None:
        self.history: deque[Tuple[int, int]] = deque(maxlen=history_len)
        self.last_algo: str = "ASTAR"
        self.last_used_algo: str = "ASTAR"

    def reset(self) -> None:
        self.history.clear()
        self.last_algo = "ASTAR"
        self.last_used_algo = "ASTAR"


_MIXED_STATE = MixedPlannerState()


def reset_mixed_state() -> None:
    _MIXED_STATE.reset()


def get_mixed_used_algo() -> str:
    return _MIXED_STATE.last_used_algo


def plan_mixed(
    env: MazeEnv,
    npc_pos: Tuple[int, int],
    player_pos: Tuple[int, int],
    mode: str,
    time_limit_ms: float = 20.0,
) -> PlanResult:
    _MIXED_STATE.history.append(npc_pos)
    hist = list(_MIXED_STATE.history)
    dist = manhattan(npc_pos, player_pos)

    is_ping_pong = (
        len(hist) >= 4
        and hist[-1] == hist[-3]
        and hist[-2] == npc_pos
    )

    if is_ping_pong:
        preferred = "UCS" if _MIXED_STATE.last_algo != "UCS" else "BFS"
    elif mode == "EVADE":
        preferred = "BFS" if env.state.k_power > 5 else "ASTAR"
    elif dist <= 4:
        preferred = "GREEDY"
    elif env.state.ticks % 8 == 0 and _MIXED_STATE.last_algo == "ASTAR":
        preferred = "BFS"
    else:
        preferred = "ASTAR"

    algo_map: Dict[str, PlannerFn] = {
        "ASTAR": plan_astar,
        "GREEDY": plan_greedy,
        "BFS": plan_bfs,
        "UCS": plan_ucs,
    }
    order = [preferred] + [k for k in ("ASTAR", "BFS", "UCS", "GREEDY") if k != preferred]

    last_result: Optional[PlanResult] = None
    for candidate in order:
        res = algo_map[candidate](env, npc_pos, player_pos, mode, time_limit_ms)
        last_result = res
        if res.path or res.action != "STAY":
            _MIXED_STATE.last_algo = candidate
            _MIXED_STATE.last_used_algo = candidate
            return res

    _MIXED_STATE.last_used_algo = "NONE"
    return last_result  # type: ignore[return-value]