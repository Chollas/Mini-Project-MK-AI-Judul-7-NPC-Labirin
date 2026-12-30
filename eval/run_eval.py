import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple

from src.env.maze import MazeEnv
from src.llm.dialogue import DialogueResult, generate_npc_dialogue
from src.llm.moderator import moderate_json_detailed
from src.planners.astar import plan_astar
from src.planners.base import PlanResult, manhattan
from src.planners.baseline import plan_bfs, plan_dfs, plan_ucs
from src.planners.greedy import plan_greedy
from src.planners.mixed import get_mixed_used_algo, plan_mixed, reset_mixed_state

PlannerFn = Callable[[MazeEnv, tuple, tuple, str, float], PlanResult]

PLANNERS: List[Tuple[str, PlannerFn]] = [
    ("ASTAR", plan_astar),
    ("GREEDY", plan_greedy),
    ("BFS", plan_bfs),
    ("DFS", plan_dfs),
    ("UCS", plan_ucs),
    ("MIXED", plan_mixed),
]

DEFAULT_LLM_EVENTS: List[Tuple[str, str]] = [
    ("START_CHASE", "CHASE"),
    ("ENTER_EVADE", "EVADE"),
    ("EXIT_EVADE", "CHASE"),
]


def _maybe_load_llm_caller(enabled: bool) -> Optional[Callable[[str, str], str]]:
    if not enabled:
        return None
    try:
        from src.llm.gemini_client import call_gemini
        return call_gemini
    except Exception:
        return None


def _is_dialogue_safe(res: DialogueResult) -> bool:
    dialog_text = (res.dialog or "").strip()
    if not dialog_text:
        return False
    ekspresi_text = (res.ekspresi or "sportif").strip()
    payload = json.dumps({"dialog": dialog_text, "ekspresi": ekspresi_text})
    mod = moderate_json_detailed(payload)
    return bool(mod.ok)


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
    astar_ref = plan_astar(env, env.state.npc_pos, env.state.player_pos, mode, time_limit_ms)
    cost_ratio = (
        round(result.path_cost / astar_ref.path_cost, 4)
        if result.found and astar_ref.found and astar_ref.path_cost > 0
        else None
    )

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
        "astar_cost": astar_ref.path_cost if astar_ref.found else None,
        "path_cost_ratio": cost_ratio,
        "nodes_expanded": result.nodes_expanded,
        "elapsed_ms": round(result.elapsed_ms, 4),
        "first_action": result.action,
    }


def evaluate_llm_samples(
    map_files: List[Path],
    caller: Optional[Callable[[str, str], str]],
    samples_per_map: int = 3,
    cooldown_sec: float = 0.0,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if samples_per_map <= 0:
        return rows

    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    for map_path in map_files:
        env = MazeEnv.from_file(str(map_path))
        dist = manhattan(env.state.npc_pos, env.state.player_pos)
        for i in range(samples_per_map):
            event_type, mode = DEFAULT_LLM_EVENTS[i % len(DEFAULT_LLM_EVENTS)]
            res = generate_npc_dialogue(
                event_type=event_type,
                mode=mode,
                dist=dist,
                k_power=5 if mode == "EVADE" else 0,
                planner="MIXED",
                ticks=env.state.ticks + i,
                caller=caller,
            )
            is_fallback = res.source.lower() != "llm"
            is_safe = _is_dialogue_safe(res)
            rows.append(
                {
                    "map": map_path.name,
                    "sample_idx": i,
                    "event_type": event_type,
                    "mode": mode,
                    "model": model_name if caller else "OFFLINE_FALLBACK",
                    "source": res.source,
                    "is_fallback": is_fallback,
                    "is_safe": is_safe,
                    "reason": res.reason,
                    "latency_ms": round(res.latency_ms, 2),
                    "dialog_len": len(res.dialog or ""),
                }
            )
            if caller and cooldown_sec > 0 and i < samples_per_map - 1:
                time.sleep(cooldown_sec)
    return rows


def print_summary(rows: List[Dict[str, object]]) -> None:
    print("\n=== RINGKASAN EVALUASI PLANNER ===")
    print(
        f"{'Planner':<8} | {'Runs':>4} | {'Found':>5} | {'Timeout':>7} | "
        f"{'Avg Cost':>8} | {'Ratio':>6} | {'Avg Nodes':>9} | {'Avg ms':>8}"
    )
    print("-" * 79)
    for name, _ in PLANNERS:
        subset = [r for r in rows if r["planner"] == name]
        if not subset:
            continue
        runs = len(subset)
        found = sum(1 for r in subset if r["found"])
        timeouts = sum(1 for r in subset if r["timed_out"])
        found_rows = [r for r in subset if r["found"]]
        avg_cost = sum(r["path_cost"] for r in found_rows) / len(found_rows) if found_rows else 0.0
        ratios = [r["path_cost_ratio"] for r in found_rows if r["path_cost_ratio"] is not None]
        avg_ratio = sum(ratios) / len(ratios) if ratios else 0.0
        avg_nodes = sum(r["nodes_expanded"] for r in subset) / runs
        avg_ms = sum(r["elapsed_ms"] for r in subset) / runs
        print(
            f"{name:<8} | {runs:>4} | {found:>5} | {timeouts:>7} | "
            f"{avg_cost:>8.2f} | {avg_ratio:>6.3f} | {avg_nodes:>9.2f} | {avg_ms:>8.3f}"
        )


def print_llm_summary(llm_rows: List[Dict[str, object]]) -> None:
    if not llm_rows:
        return
    total = len(llm_rows)
    llm_ok = sum(1 for r in llm_rows if not r["is_fallback"])
    fallback_cnt = total - llm_ok
    safe_cnt = sum(1 for r in llm_rows if r["is_safe"])
    avg_lat = sum(r["latency_ms"] for r in llm_rows) / total

    reasons: Dict[str, int] = {}
    for r in llm_rows:
        key = str(r["reason"] or "unknown")
        reasons[key] = reasons.get(key, 0) + 1

    print("\n=== RINGKASAN EVALUASI LLM / DIALOG ===")
    print(f"Total Sampel  : {total}")
    print(f"LLM Sukses    : {llm_ok} ({llm_ok / total * 100:.1f}%)")
    print(f"Fallback Rate : {fallback_cnt / total * 100:.1f}% ({fallback_cnt}/{total})")
    print(f"Safety Rate   : {safe_cnt / total * 100:.1f}% ({safe_cnt}/{total})")
    print(f"Avg Latency   : {avg_lat:.1f} ms")
    print("Reasons       : " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi headless planner & LLM NPC Game Labirin")
    parser.add_argument("--maps-dir", type=str, default="data/maps", help="Folder peta .txt")
    parser.add_argument("--pattern", type=str, default="s*.txt", help="Pola nama file peta")
    parser.add_argument("--out", type=str, default="eval/results.csv", help="Path output CSV planner")
    parser.add_argument("--mode", type=str, default="CHASE", choices=["CHASE", "EVADE"], help="Mode NPC")
    parser.add_argument("--time-limit-ms", type=float, default=20.0, help="Batas waktu planner (ms)")
    parser.add_argument("--llm", action="store_true", help="Aktifkan evaluasi dialog Gemini API")
    parser.add_argument(
        "--llm-samples",
        type=int,
        default=0,
        help="Jumlah sampel dialog per peta (0 = nonaktif)",
    )
    parser.add_argument(
        "--llm-cooldown-sec",
        type=float,
        default=0.0,
        help="Jeda antar panggilan LLM saat batch (detik)",
    )
    parser.add_argument(
        "--llm-out",
        type=str,
        default="eval/llm_results.csv",
        help="Path output CSV evaluasi LLM",
    )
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
    _write_csv(out_path, all_rows)
    print(f"Selesai! {len(all_rows)} baris planner disimpan ke {out_path}")
    print_summary(all_rows)

    if args.llm_samples > 0:
        caller = _maybe_load_llm_caller(args.llm)
        llm_rows = evaluate_llm_samples(
            map_files=map_files,
            caller=caller,
            samples_per_map=args.llm_samples,
            cooldown_sec=args.llm_cooldown_sec,
        )
        llm_out_path = Path(args.llm_out)
        _write_csv(llm_out_path, llm_rows)
        print(f"\nSelesai! {len(llm_rows)} baris LLM disimpan ke {llm_out_path}")
        print_llm_summary(llm_rows)


if __name__ == "__main__":
    main()