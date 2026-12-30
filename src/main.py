import argparse
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
import pygame

from src.env.maze import MazeEnv
from src.llm.dialogue import DialogueResult, generate_npc_dialogue
from src.planners.astar import plan_astar
from src.planners.base import PlanResult, manhattan
from src.planners.baseline import plan_bfs, plan_dfs, plan_ucs
from src.planners.greedy import plan_greedy
from src.planners.mixed import get_mixed_used_algo, plan_mixed, reset_mixed_state

PlannerFn = Callable[[MazeEnv, tuple, tuple, str, float], PlanResult]

PLANNERS: List[tuple[str, PlannerFn]] = [
    ("ASTAR", plan_astar),
    ("GREEDY", plan_greedy),
    ("BFS", plan_bfs),
    ("DFS", plan_dfs),
    ("UCS", plan_ucs),
    ("MIXED", plan_mixed),
]

DEFAULT_MAP = [
    "###############",
    "#S..#.....T..E#",
    "#.#.#.###.#.###",
    "#.#...#...#...#",
    "#.###.#.###.#.#",
    "#...O.#.....#.#",
    "###.###.#####.#",
    "#.....#.......#",
    "#.###.#####.###",
    "#.#...#...T...#",
    "#.#.###.#.###.#",
    "#...#...#...O.#",
    "#.###.###.###.#",
    "#........P....#",
    "###############",
]

COLORS: Dict[str, tuple[int, int, int]] = {
    "bg": (15, 23, 42),
    "wall": (51, 65, 85),
    "floor": (241, 245, 249),
    "grid": (203, 213, 225),
    "path": (59, 130, 246),
    "player": (16, 185, 129),
    "npc_chase": (220, 38, 38),
    "npc_evade": (14, 165, 233),
    "token": (245, 158, 11),
    "power": (168, 85, 247),
    "exit": (34, 197, 94),
    "panel": (30, 41, 59),
    "btn": (51, 65, 85),
    "btn_active": (37, 99, 235),
    "text": (248, 250, 252),
    "muted": (203, 213, 225),
}

LLM_EVENT_COOLDOWN_SEC = 2.0
LLM_CACHE_TTL_SEC = 45.0


def load_env(map_path: Optional[str], max_ticks: int = 300) -> MazeEnv:
    if map_path and Path(map_path).exists():
        return MazeEnv.from_file(map_path, max_ticks=max_ticks)
    return MazeEnv(DEFAULT_MAP, max_ticks=max_ticks)


def discover_maps(maps_dir: str = "data/maps", current_map: Optional[str] = None) -> List[Path]:
    folder = Path(maps_dir)
    files = sorted(folder.glob("s*.txt")) if folder.exists() else []
    if current_map:
        cur = Path(current_map)
        if cur.exists() and all(cur.resolve() != f.resolve() for f in files):
            files = [cur, *files]
    return files


def compute_fit_tile_size(
    rows: int,
    cols: int,
    base_tile_size: int = 36,
    max_board_w: int = 920,
    max_board_h: int = 720,
    min_tile_size: int = 16,
) -> int:
    if rows <= 0 or cols <= 0:
        return base_tile_size
    fit_w = max_board_w // cols
    fit_h = max_board_h // rows
    fitted = min(base_tile_size, fit_w, fit_h)
    return max(min_tile_size, fitted)


def maybe_load_gemini_caller(use_llm: bool) -> Optional[Callable[[str, str], str]]:
    if not use_llm:
        return None
    try:
        from src.llm.gemini_client import call_gemini
        return call_gemini
    except Exception:
        return None


def draw_wrapped_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color: tuple[int, int, int],
    x: int,
    y: int,
    max_width: int,
    line_height: int = 20,
    max_y: Optional[int] = None,
) -> int:
    words = text.split()
    lines: List[str] = []
    current = ""
    for w in words:
        trial = f"{current} {w}".strip()
        if font.size(trial)[0] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)

    for line in lines:
        if max_y is not None and y + line_height > max_y:
            break
        surf = font.render(line, True, color)
        surface.blit(surf, (x, y))
        y += line_height
    return y


def _log_dialogue(res: DialogueResult, round_id: int, tag: Optional[str] = None) -> None:
    label = (tag or res.source).upper()
    print(
        f"[LLM][r={round_id}][{label}] event={res.event_type} "
        f"reason={res.reason} latency_ms={res.latency_ms:.1f}"
    )


def _clone_as_cached(res: DialogueResult) -> DialogueResult:
    return DialogueResult(
        dialog=res.dialog,
        ekspresi=res.ekspresi,
        source="cache",
        reason=f"cached:{res.reason}",
        latency_ms=0.0,
        event_type=res.event_type,
    )


def run_game(
    map_path: Optional[str],
    use_llm: bool,
    tile_size: int = 36,
    panel_w: int = 320,
    max_board_w: int = 920,
    max_board_h: int = 720,
) -> None:
    pygame.init()
    caller = maybe_load_gemini_caller(use_llm)

    map_files = discover_maps("data/maps", map_path)
    map_idx = 0
    if map_path and map_files:
        cur_resolved = Path(map_path).resolve()
        for i, p in enumerate(map_files):
            if p.resolve() == cur_resolved:
                map_idx = i
                break

    font = pygame.font.SysFont("consolas", 14)
    font_bold = pygame.font.SysFont("consolas", 16, bold=True)
    clock = pygame.time.Clock()

    planner_idx = 0
    show_overlay = True
    player_queue: List[str] = []
    map_buttons: List[Tuple[pygame.Rect, int]] = []

    # State sinkronisasi worker LLM (non-blocking + latest-only queue + cache)
    llm_lock = threading.Lock()
    llm_inflight = False
    llm_seq = 0
    round_id = 0
    pending_dialogue: Optional[Tuple[int, DialogueResult, bool]] = None
    latest_queued_req: Optional[Tuple[int, str, str, int, int, str, int]] = None
    event_last_call_ts: Dict[Tuple[str, str], float] = {}
    dialogue_cache: Dict[Tuple[str, str, str], Tuple[float, DialogueResult]] = {}

    def _start_worker(req: Tuple[int, str, str, int, int, str, int]) -> None:
        nonlocal llm_inflight, llm_seq, event_last_call_ts
        req_round, event_type, mode, dist, k_power, planner_name, ticks = req

        with llm_lock:
            llm_inflight = True
            llm_seq += 1
            seq = llm_seq
            event_last_call_ts[(event_type, mode)] = time.monotonic()

        def _worker() -> None:
            nonlocal llm_inflight, pending_dialogue, latest_queued_req
            try:
                res = generate_npc_dialogue(
                    event_type=event_type,
                    mode=mode,
                    dist=dist,
                    k_power=k_power,
                    planner=planner_name,
                    ticks=ticks,
                    caller=caller,
                )
                with llm_lock:
                    if seq == llm_seq and req_round == round_id:
                        is_live_llm = res.source.lower() == "llm"
                        if is_live_llm:
                            dialogue_cache[(event_type, mode, planner_name)] = (
                                time.monotonic(),
                                res,
                            )
                        pending_dialogue = (req_round, res, is_live_llm)
            finally:
                next_req: Optional[Tuple[int, str, str, int, int, str, int]] = None
                with llm_lock:
                    llm_inflight = False
                    if latest_queued_req is not None:
                        cand_round = latest_queued_req[0]
                        latest_queued_req = None
                        if cand_round == round_id:
                            next_req = candidate = cand_round and None  # placeholder below
                if False:
                    pass

        def _worker_with_drain() -> None:
            nonlocal llm_inflight, pending_dialogue, latest_queued_req
            try:
                res = generate_npc_dialogue(
                    event_type=event_type,
                    mode=mode,
                    dist=dist,
                    k_power=k_power,
                    planner=planner_name,
                    ticks=ticks,
                    caller=caller,
                )
                with llm_lock:
                    if seq == llm_seq and req_round == round_id:
                        is_live_llm = res.source.lower() == "llm"
                        if is_live_llm:
                            dialogue_cache[(event_type, mode, planner_name)] = (
                                time.monotonic(),
                                res,
                            )
                        pending_dialogue = (req_round, res, is_live_llm)
            finally:
                next_req: Optional[Tuple[int, str, str, int, int, str, int]] = None
                with llm_lock:
                    llm_inflight = False
                    if latest_queued_req is not None:
                        if latest_queued_req[0] == round_id:
                            next_req = latest_queued_req
                        latest_queued_req = None
                if next_req is not None:
                    _start_worker(next_req)

        threading.Thread(target=_worker_with_drain, daemon=True).start()

    def enqueue_dialogue_async(
        event_type: str,
        mode: str,
        dist: int,
        k_power: int,
        planner_name: str,
        ticks: int,
        active_round: int,
        force: bool = False,
    ) -> Optional[DialogueResult]:
        if not caller:
            return None

        now = time.monotonic()
        cache_key = (event_type, mode, planner_name)
        event_key = (event_type, mode)

        cached_res: Optional[DialogueResult] = None
        req = (active_round, event_type, mode, dist, k_power, planner_name, ticks)

        with llm_lock:
            cached_entry = dialogue_cache.get(cache_key)
            if cached_entry is not None:
                cached_ts, cached_obj = cached_entry
                if (now - cached_ts) <= LLM_CACHE_TTL_SEC:
                    cached_res = _clone_as_cached(cached_obj)

            if not force:
                last_ts = event_last_call_ts.get(event_key, -1e9)
                if (now - last_ts) < LLM_EVENT_COOLDOWN_SEC:
                    return cached_res

            if llm_inflight:
                # Simpan hanya event terbaru (1 slot) agar transisi mode tidak terbuang
                latest_queued_req = req
                return cached_res

        _start_worker(req)
        return cached_res

    def start_round(
        target_map: Optional[Path],
    ) -> Tuple[MazeEnv, pygame.Surface, int, int, int, PlanResult, DialogueResult]:
        nonlocal player_queue, round_id, llm_seq, pending_dialogue, latest_queued_req
        player_queue.clear()
        reset_mixed_state()

        with llm_lock:
            round_id += 1
            llm_seq += 1
            pending_dialogue = None
            latest_queued_req = None
            current_round = round_id

        new_env = load_env(str(target_map) if target_map else None)
        active_ts = compute_fit_tile_size(
            rows=new_env.rows,
            cols=new_env.cols,
            base_tile_size=tile_size,
            max_board_w=max_board_w,
            max_board_h=max_board_h,
        )
        bw = new_env.cols * active_ts
        bh = max(new_env.rows * active_ts, 620)
        surf = pygame.display.set_mode((bw + panel_w, bh))
        label = target_map.name if target_map else "DEFAULT"
        pygame.display.set_caption(f"NPC Game Labirin — {label} ({active_ts}px)")

        p_name, p_fn = PLANNERS[planner_idx]
        plan = p_fn(new_env, new_env.state.npc_pos, new_env.state.player_pos, new_env.state.mode, 20.0)

        fallback_dlg = generate_npc_dialogue(
            event_type="START_CHASE",
            mode=new_env.state.mode,
            dist=manhattan(new_env.state.npc_pos, new_env.state.player_pos),
            k_power=new_env.state.k_power,
            planner=p_name,
            ticks=new_env.state.ticks,
            caller=None,
        )

        cached = enqueue_dialogue_async(
            event_type="START_CHASE",
            mode=new_env.state.mode,
            dist=manhattan(new_env.state.npc_pos, new_env.state.player_pos),
            k_power=new_env.state.k_power,
            planner_name=p_name,
            ticks=new_env.state.ticks,
            active_round=current_round,
            force=True,
        )
        dlg = cached if cached is not None else fallback_dlg
        _log_dialogue(dlg, current_round, tag="CACHE_PRE" if cached else "PRE")
        return new_env, surf, bw, bh, active_ts, plan, dlg

    active_map = map_files[map_idx] if map_files else None
    env, screen, board_w, board_h, active_ts, last_plan, last_dialogue = start_round(active_map)

    running = True
    while running:
        planner_name, planner_fn = PLANNERS[planner_idx]

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for rect, idx in map_buttons:
                    if rect.collidepoint(event.pos):
                        map_idx = idx
                        env, screen, board_w, board_h, active_ts, last_plan, last_dialogue = start_round(map_files[map_idx])
                        break
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    current_target = map_files[map_idx] if map_files else None
                    env, screen, board_w, board_h, active_ts, last_plan, last_dialogue = start_round(current_target)
                elif event.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET) and map_files:
                    delta = -1 if event.key == pygame.K_LEFTBRACKET else 1
                    map_idx = (map_idx + delta) % len(map_files)
                    env, screen, board_w, board_h, active_ts, last_plan, last_dialogue = start_round(map_files[map_idx])
                elif event.key == pygame.K_TAB:
                    planner_idx = (planner_idx + 1) % len(PLANNERS)
                    planner_name, planner_fn = PLANNERS[planner_idx]
                    if planner_name == "MIXED":
                        reset_mixed_state()
                    last_plan = planner_fn(
                        env, env.state.npc_pos, env.state.player_pos, env.state.mode, 20.0
                    )
                elif event.key == pygame.K_g:
                    show_overlay = not show_overlay
                elif not env.state.done:
                    key_map = {
                        pygame.K_UP: "UP",
                        pygame.K_w: "UP",
                        pygame.K_DOWN: "DOWN",
                        pygame.K_s: "DOWN",
                        pygame.K_LEFT: "LEFT",
                        pygame.K_a: "LEFT",
                        pygame.K_RIGHT: "RIGHT",
                        pygame.K_d: "RIGHT",
                    }
                    if event.key in key_map:
                        player_queue.append(key_map[event.key])

        if player_queue and not env.state.done:
            p_act = player_queue.pop(0)
            planner_name, planner_fn = PLANNERS[planner_idx]
            last_plan = planner_fn(
                env, env.state.npc_pos, env.state.player_pos, env.state.mode, 20.0
            )
            state, transition_event = env.step(p_act, last_plan.action)

            if transition_event:
                cached = enqueue_dialogue_async(
                    event_type=transition_event,
                    mode=state.mode,
                    dist=manhattan(state.npc_pos, state.player_pos),
                    k_power=state.k_power,
                    planner_name=planner_name,
                    ticks=state.ticks,
                    active_round=round_id,
                    force=False,
                )
                if cached is not None:
                    last_dialogue = cached
                    _log_dialogue(last_dialogue, round_id, tag="CACHE")
                else:
                    last_dialogue = generate_npc_dialogue(
                        event_type=transition_event,
                        mode=state.mode,
                        dist=manhattan(state.npc_pos, state.player_pos),
                        k_power=state.k_power,
                        planner=planner_name,
                        ticks=state.ticks,
                        caller=None,
                    )
                    _log_dialogue(last_dialogue, round_id, tag="PRE")

        # Ambil hasil worker LLM jika sudah siap
        with llm_lock:
            is_thinking = llm_inflight or (latest_queued_req is not None)
            if pending_dialogue is not None:
                res_round, res_obj, is_live_llm = pending_dialogue
                pending_dialogue = None
                if res_round == round_id:
                    # Jangan timpa dialog LLM/CACHE yang sudah tampil dengan FALLBACK
                    if is_live_llm or last_dialogue.source.lower() not in ("llm", "cache"):
                        last_dialogue = res_obj
                    _log_dialogue(res_obj, res_round)

        pad = max(2, active_ts // 9)
        line_w = 2 if active_ts >= 24 else 1

        # Render grid
        screen.fill(COLORS["bg"])
        for r in range(env.rows):
            for c in range(env.cols):
                pos = (r, c)
                rect = pygame.Rect(c * active_ts, r * active_ts, active_ts, active_ts)
                color = COLORS["wall"] if pos in env.walls else COLORS["floor"]
                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, COLORS["grid"], rect, 1)

        if env.exit_pos:
            er, ec = env.exit_pos
            pygame.draw.rect(
                screen,
                COLORS["exit"],
                (ec * active_ts + pad, er * active_ts + pad, active_ts - pad * 2, active_ts - pad * 2),
            )

        for tr, tc in env.state.tokens_left:
            pygame.draw.circle(
                screen,
                COLORS["token"],
                (tc * active_ts + active_ts // 2, tr * active_ts + active_ts // 2),
                max(2, active_ts // 5),
            )

        for pr, pc in env.state.power_ups_left:
            pygame.draw.circle(
                screen,
                COLORS["power"],
                (pc * active_ts + active_ts // 2, pr * active_ts + active_ts // 2),
                max(3, active_ts // 3),
            )

        if show_overlay and len(last_plan.path) > 1:
            pts = [(c * active_ts + active_ts // 2, r * active_ts + active_ts // 2) for r, c in last_plan.path]
            pygame.draw.lines(screen, COLORS["path"], False, pts, line_w + 1)

        pyr, pyc = env.state.player_pos
        pygame.draw.circle(
            screen,
            COLORS["player"],
            (pyc * active_ts + active_ts // 2, pyr * active_ts + active_ts // 2),
            max(3, active_ts // 2 - pad),
        )

        nr, nc = env.state.npc_pos
        npc_color = COLORS["npc_evade"] if env.state.mode == "EVADE" else COLORS["npc_chase"]
        pygame.draw.rect(
            screen,
            npc_color,
            (nc * active_ts + pad, nr * active_ts + pad, active_ts - pad * 2, active_ts - pad * 2),
            border_radius=max(2, active_ts // 6),
        )

        # Render panel samping
        panel_rect = pygame.Rect(board_w, 0, panel_w, board_h)
        pygame.draw.rect(screen, COLORS["panel"], panel_rect)

        x = board_w + 14
        content_w = panel_w - 28
        y = 14
        y = draw_wrapped_text(screen, "STATUS & TELEMETRI", font_bold, COLORS["text"], x, y, content_w, 20) + 4

        planner_label = f"MIXED ({get_mixed_used_algo()})" if planner_name == "MIXED" else planner_name
        map_label = map_files[map_idx].name if map_files else "DEFAULT"
        llm_status = "THINKING" if (caller and is_thinking) else ("GEMINI" if caller else "OFFLINE")
        stats = [
            f"Map        : {map_label} ([/])",
            f"Tile Size  : {active_ts}px (auto)",
            f"Planner    : {planner_label} (Tab)",
            f"Mode       : {env.state.mode}",
            f"Power-Up   : {env.state.k_power} tick",
            f"Tick       : {env.state.ticks}/{env.max_ticks}",
            f"Nodes Exp  : {last_plan.nodes_expanded}",
            f"Path Cost  : {last_plan.path_cost}",
            f"Plan Time  : {last_plan.elapsed_ms:.2f} ms",
            f"Overlay    : {'ON' if show_overlay else 'OFF'} (G)",
            f"LLM Mode   : {llm_status}",
        ]
        for line in stats:
            y = draw_wrapped_text(screen, line, font, COLORS["text"], x, y, content_w, 18)

        # Zona footer terkunci di bagian bawah panel
        footer_h = 52
        footer_top = board_h - footer_h
        footer_line_y = footer_top - 8
        done_reserve = 26 if env.state.done else 0
        dialog_min_h = 74 + done_reserve

        # Tombol pemilihan level (grid 4 kolom di panel)
        map_buttons.clear()
        if map_files:
            y += 8
            y = draw_wrapped_text(screen, "PILIH LEVEL (KLIK)", font_bold, COLORS["text"], x, y, content_w, 20) + 4
            cols_btn = 4
            gap = 6
            btn_w = (content_w - gap * (cols_btn - 1)) // cols_btn
            btn_h = 26
            btn_limit_y = footer_line_y - dialog_min_h - 14
            rows_used = 0
            for i, p in enumerate(map_files):
                row_i, col_i = divmod(i, cols_btn)
                bx = x + col_i * (btn_w + gap)
                by = y + row_i * (btn_h + gap)
                if by + btn_h > btn_limit_y:
                    break
                rect = pygame.Rect(bx, by, btn_w, btn_h)
                map_buttons.append((rect, i))
                bg_col = COLORS["btn_active"] if i == map_idx else COLORS["btn"]
                pygame.draw.rect(screen, bg_col, rect, border_radius=4)
                short_name = p.stem[:6]
                txt = font.render(short_name, True, COLORS["text"])
                screen.blit(txt, (bx + (btn_w - txt.get_width()) // 2, by + (btn_h - txt.get_height()) // 2))
                rows_used = max(rows_used, row_i + 1)
            y += rows_used * (btn_h + gap) + 8

        # Garis pemisah & area dialog (terkunci di atas footer)
        dialog_y = min(max(y, 10), footer_line_y - dialog_min_h)
        pygame.draw.line(screen, COLORS["grid"], (x, footer_line_y), (board_w + panel_w - 14, footer_line_y), 1)

        src_label = "THINKING" if (caller and is_thinking and last_dialogue.source.lower() == "fallback") else last_dialogue.source.upper()
        dialog_header = f"DIALOG ({src_label})"
        if caller and is_thinking and src_label != "THINKING":
            dialog_header = f"{dialog_header} · SYNC"

        dialog_text_max_y = footer_line_y - 26 if env.state.done else footer_line_y - 4
        dy = draw_wrapped_text(
            screen,
            dialog_header,
            font_bold,
            COLORS["token"],
            x,
            dialog_y,
            content_w,
            20,
            max_y=footer_line_y - 4,
        )
        dy = draw_wrapped_text(
            screen,
            f"\"{last_dialogue.dialog}\"",
            font,
            COLORS["text"],
            x,
            dy,
            content_w,
            18,
            max_y=dialog_text_max_y,
        )

        if env.state.done:
            draw_wrapped_text(
                screen,
                f"SELESAI: {env.state.winner} (R)",
                font_bold,
                COLORS["exit"],
                x,
                min(dy + 4, footer_line_y - 22),
                content_w,
                18,
                max_y=footer_line_y - 2,
            )

        # Footer instruksi 2 baris (tidak terpotong)
        pygame.draw.rect(screen, COLORS["panel"], (board_w, footer_top, panel_w, footer_h))
        draw_wrapped_text(
            screen,
            "WASD/Panah | Tab: algo | [/]: map",
            font,
            COLORS["muted"],
            x,
            footer_top + 4,
            content_w,
            18,
            max_y=footer_top + 24,
        )
        draw_wrapped_text(
            screen,
            "Klik level | G: overlay | R: reset",
            font,
            COLORS["muted"],
            x,
            footer_top + 24,
            content_w,
            18,
            max_y=board_h - 2,
        )

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="NPC Game Labirin (Pygame)")
    parser.add_argument("--map", type=str, default="data/maps/s01.txt", help="Path file peta labirin")
    parser.add_argument("--llm", action="store_true", help="Aktifkan panggilan Gemini API saat transisi")
    parser.add_argument("--tile-size", type=int, default=36, help="Ukuran sel grid maksimum (px)")
    parser.add_argument("--max-board-w", type=int, default=920, help="Batas lebar papan otomatis (px)")
    parser.add_argument("--max-board-h", type=int, default=720, help="Batas tinggi papan otomatis (px)")
    args = parser.parse_args()
    run_game(
        map_path=args.map,
        use_llm=args.llm,
        tile_size=args.tile_size,
        max_board_w=args.max_board_w,
        max_board_h=args.max_board_h,
    )


if __name__ == "__main__":
    main()