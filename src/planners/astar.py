import heapq
import time
from typing import Dict, Optional, Set, Tuple
from src.env.maze import Coord, MazeEnv
from src.planners.base import (
    PlanResult,
    fallback_action,
    get_evade_target,
    manhattan,
    reconstruct_path,
)


def plan_astar(
    env: MazeEnv,
    start: Coord,
    player_pos: Coord,
    mode: str = "CHASE",
    time_limit_ms: float = 20.0,
) -> PlanResult:
    t0 = time.perf_counter()
    goal = get_evade_target(env, start, player_pos) if mode == "EVADE" else player_pos

    if start == goal:
        return PlanResult(action="STAY", path=[start], path_cost=0, nodes_expanded=0,
                          elapsed_ms=(time.perf_counter() - t0) * 1000, found=True)

    # (f, h, tie_counter, pos)
    counter = 0
    h0 = manhattan(start, goal)
    open_heap = [(h0, h0, counter, start)]
    g_score: Dict[Coord, int] = {start: 0}
    came_from: Dict[Coord, Tuple[Optional[Coord], Optional[str]]] = {start: (None, None)}
    closed: Set[Coord] = set()
    nodes_expanded = 0

    while open_heap:
        if (time.perf_counter() - t0) * 1000 > time_limit_ms:
            act = fallback_action(env, start, player_pos, maximize=(mode == "EVADE"))
            return PlanResult(action=act, nodes_expanded=nodes_expanded,
                              elapsed_ms=(time.perf_counter() - t0) * 1000,
                              timed_out=True, found=False)

        _, _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        nodes_expanded += 1

        if cur == goal:
            path, actions = reconstruct_path(came_from, goal)
            return PlanResult(
                action=actions[0] if actions else "STAY",
                path=path,
                path_cost=len(actions),
                nodes_expanded=nodes_expanded,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                found=True,
            )

        for action, nxt in env.get_neighbors(cur):
            if nxt in closed:
                continue
            tentative_g = g_score[cur] + 1
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                came_from[nxt] = (cur, action)
                h = manhattan(nxt, goal)
                counter += 1
                heapq.heappush(open_heap, (tentative_g + h, h, counter, nxt))

    # Jika tidak ada jalur (peta terisolasi / S17)
    return PlanResult(
        action="STAY",
        nodes_expanded=nodes_expanded,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        found=False,
    )