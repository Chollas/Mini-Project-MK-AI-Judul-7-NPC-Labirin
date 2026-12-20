import argparse
import csv
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from src.env.maze import MazeEnv
from src.planners.mixed import get_mixed_used_algo, plan_mixed, reset_mixed_state
from src.planners.astar import plan_astar
from src.planners.base import PlanResult
from src.planners.baseline import plan_bfs, plan_dfs, plan_ucs
from src.planners.greedy import plan_greedy

PlannerFn = Callable[[MazeEnv, tuple, tuple, str, float], PlanResult]

PLANNERS: List[Tuple[str, PlannerFn]] = [
    ("ASTAR", plan_astar),
    ("GREEDY", plan_greedy),
    ("BFS", plan_bfs),
    ("DFS", plan_dfs),
    ("UCS", plan_ucs),
    ("MIXED", plan_mixed),
]


def evaluate_map(
    map_path: Path,
    planner_name: str,
    planner_fn: PlannerFn,
    mode: str = "CHASE",
    time_limit_ms: float = 20.0,
) -> Dict[str, object]:
    env = MazeEnv.from_file(str(map_path))
    if planner_name == "MIXED":
        reset_mixed_state()

    result = planner_fn(
        env,
        env.state.npc_pos,
        env.state.player_pos,
        mode,
        time_limit_ms,
    )
    mixed_algo = get_mixed_used_algo() if planner_name == "MIXED" else ""

    return {
        "map": map_path.name,
        "rows": env.rows,
        "cols": env.cols,
        "mode": mode,
        "planner": planner_name,
        "mixed_algo": mixed_algo,
        "found": result.found,
        "timed_out": result.timed_out,
        "path_cost": result.path_cost,
        "nodes_expanded": result.nodes_expanded,
        "elapsed_ms": round(result.elapsed_ms, 4),
        "first_action": result.action,
    }


def print_summary(rows: List[Dict[str, object]]) -> None:
    print("\n=== RINGKASAN EVALUASI ===")
    print(f"{'Planner':<8} | {'Runs':>4} | {'Found':>5} | {'Timeout':>7} | {'Avg Cost':>8} | {'Avg Nodes':>9} | {'Avg ms':>8}")
    print("-" * 68)
    for name, _ in PLANNERS:
        subset = [r for r in rows if r["planner"] == name]
        if not subset:
            continue
        runs = len(subset)
        found = sum(1 for r in subset if r["found"])
        timeouts = sum(1 for r in subset if r["timed_out"])
        found_rows = [r for r in subset if r["found"]]
        avg_cost = sum(r["path_cost"] for r in found_rows) / len(found_rows) if found_rows else 0.0
        avg_nodes = sum(r["nodes_expanded"] for r in subset) / runs
        avg_ms = sum(r["elapsed_ms"] for r in subset) / runs
        print(
            f"{name:<8} | {runs:>4} | {found:>5} | {timeouts:>7} | "
            f"{avg_cost:>8.2f} | {avg_nodes:>9.2f} | {avg_ms:>8.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi headless planner NPC Game Labirin")
    parser.add_argument("--maps-dir", type=str, default="data/maps", help="Folder peta .txt")
    parser.add_argument("--pattern", type=str, default="s*.txt", help="Pola nama file peta")
    parser.add_argument("--out", type=str, default="eval/results.csv", help="Path output CSV")
    parser.add_argument("--mode", type=str, default="CHASE", choices=["CHASE", "EVADE"], help="Mode NPC")
    parser.add_argument("--time-limit-ms", type=float, default=20.0, help="Batas waktu planner (ms)")
    args = parser.parse_args()

    maps_dir = Path(args.maps_dir)
    map_files = sorted(maps_dir.glob(args.pattern))
    if not map_files:
        raise FileNotFoundError(f"Tidak ada file peta yang cocok di {maps_dir}/{args.pattern}")

    all_rows: List[Dict[str, object]] = []
    for map_path in map_files:
        for planner_name, planner_fn in PLANNERS:
            row = evaluate_map(
                map_path=map_path,
                planner_name=planner_name,
                planner_fn=planner_fn,
                mode=args.mode,
                time_limit_ms=args.time_limit_ms,
            )
            all_rows.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Selesai! {len(all_rows)} baris disimpan ke {out_path}")
    print_summary(all_rows)


if __name__ == "__main__":
    main()