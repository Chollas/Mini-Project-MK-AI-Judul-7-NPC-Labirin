from collections import deque
import heapq
import time
from typing import Dict, Optional, Set, Tuple
from src.env.maze import Coord, MazeEnv
from src.planners.base import (
    PlanResult,
    fallback_action,
    get_evade_target,
    reconstruct_path,
)


def plan_bfs(
    env: MazeEnv,
    start: Coord,
    player_pos: Coord,
    mode: str = "CHASE",
    time_limit_ms: float = 20.0,
) -> PlanResult:
    t0 = time.perf_counter()
    goal = get_evade_target(env, start, player_pos) if mode == "EVADE" else player_pos
    if start == goal:
        return PlanResult(action="STAY", path=[start], found=True)

    queue = deque([start])
    came_from: Dict[Coord, Tuple[Optional[Coord], Optional[str]]] = {start: (None, None)}
    visited: Set[Coord] = {start}
    nodes_expanded = 0

    while queue:
        if (time.perf_counter() - t0) * 1000 > time_limit_ms:
            act = fallback_action(env, start, player_pos, maximize=(mode == "EVADE"))
            return PlanResult(action=act, nodes_expanded=nodes_expanded,
                              elapsed_ms=(time.perf_counter() - t0) * 1000, timed_out=True)

        cur = queue.popleft()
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
            if nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = (cur, action)
                queue.append(nxt)

    return PlanResult(action="STAY", nodes_expanded=nodes_expanded,
                      elapsed_ms=(time.perf_counter() - t0) * 1000, found=False)


def plan_dfs(
    env: MazeEnv,
    start: Coord,
    player_pos: Coord,
    mode: str = "CHASE",
    time_limit_ms: float = 20.0,
) -> PlanResult:
    t0 = time.perf_counter()
    goal = get_evade_target(env, start, player_pos) if mode == "EVADE" else player_pos
    if start == goal:
        return PlanResult(action="STAY", path=[start], found=True)

    stack = [start]
    came_from: Dict[Coord, Tuple[Optional[Coord], Optional[str]]] = {start: (None, None)}
    visited: Set[Coord] = {start}
    nodes_expanded = 0

    while stack:
        if (time.perf_counter() - t0) * 1000 > time_limit_ms:
            act = fallback_action(env, start, player_pos, maximize=(mode == "EVADE"))
            return PlanResult(action=act, nodes_expanded=nodes_expanded,
                              elapsed_ms=(time.perf_counter() - t0) * 1000, timed_out=True)

        cur = stack.pop()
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
            if nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = (cur, action)
                stack.append(nxt)

    return PlanResult(action="STAY", nodes_expanded=nodes_expanded,
                      elapsed_ms=(time.perf_counter() - t0) * 1000, found=False)


def plan_ucs(
    env: MazeEnv,
    start: Coord,
    player_pos: Coord,
    mode: str = "CHASE",
    time_limit_ms: float = 20.0,
) -> PlanResult:
    t0 = time.perf_counter()
    goal = get_evade_target(env, start, player_pos) if mode == "EVADE" else player_pos
    if start == goal:
        return PlanResult(action="STAY", path=[start], found=True)

    counter = 0
    heap = [(0, counter, start)]
    g_score: Dict[Coord, int] = {start: 0}
    came_from: Dict[Coord, Tuple[Optional[Coord], Optional[str]]] = {start: (None, None)}
    closed: Set[Coord] = set()
    nodes_expanded = 0

    while heap:
        if (time.perf_counter() - t0) * 1000 > time_limit_ms:
            act = fallback_action(env, start, player_pos, maximize=(mode == "EVADE"))
            return PlanResult(action=act, nodes_expanded=nodes_expanded,
                              elapsed_ms=(time.perf_counter() - t0) * 1000, timed_out=True)

        cost, _, cur = heapq.heappop(heap)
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
            new_cost = cost + 1
            if new_cost < g_score.get(nxt, float("inf")):
                g_score[nxt] = new_cost
                came_from[nxt] = (cur, action)
                counter += 1
                heapq.heappush(heap, (new_cost, counter, nxt))

    return PlanResult(action="STAY", nodes_expanded=nodes_expanded,
                      elapsed_ms=(time.perf_counter() - t0) * 1000, found=False)