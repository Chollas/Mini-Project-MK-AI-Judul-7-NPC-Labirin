import argparse
from pathlib import Path
import random
from typing import List, Tuple

Coord = Tuple[int, int]


def generate_maze(
    rows: int,
    cols: int,
    seed: int,
    num_tokens: int = 2,
    num_power: int = 2,
    include_exit: bool = True,
) -> List[str]:
    rows = rows if rows % 2 == 1 else rows + 1
    cols = cols if cols % 2 == 1 else cols + 1
    rng = random.Random(seed)

    grid = [["#" for _ in range(cols)] for _ in range(rows)]

    def carve(r: int, c: int) -> None:
        grid[r][c] = "."
        dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]
        rng.shuffle(dirs)
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 1 <= nr < rows - 1 and 1 <= nc < cols - 1 and grid[nr][nc] == "#":
                grid[r + dr // 2][c + dc // 2] = "."
                carve(nr, nc)

    carve(1, 1)

    # Buka beberapa dinding agar ada loop dan jalur alternatif
    for _ in range((rows * cols) // 18):
        r = rng.randrange(1, rows - 1)
        c = rng.randrange(1, cols - 1)
        if grid[r][c] == "#":
            grid[r][c] = "."

    floors: List[Coord] = [
        (r, c)
        for r in range(1, rows - 1)
        for c in range(1, cols - 1)
        if grid[r][c] == "."
    ]
    rng.shuffle(floors)

    npc = floors.pop()
    player = floors.pop()
    grid[npc[0]][npc[1]] = "S"
    grid[player[0]][player[1]] = "P"

    if include_exit and floors:
        er, ec = floors.pop()
        grid[er][ec] = "E"

    for _ in range(min(num_tokens, len(floors))):
        tr, tc = floors.pop()
        grid[tr][tc] = "T"

    for _ in range(min(num_power, len(floors))):
        pr, pc = floors.pop()
        grid[pr][pc] = "O"

    return ["".join(row) for row in grid]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator peta labirin deterministik")
    parser.add_argument("--out-dir", type=str, default="data/maps/generated", help="Folder output")
    parser.add_argument("--count", type=int, default=5, help="Jumlah peta yang dibuat")
    parser.add_argument("--rows", type=int, default=15, help="Jumlah baris (dibulatkan ke ganjil)")
    parser.add_argument("--cols", type=int, default=15, help="Jumlah kolom (dibulatkan ke ganjil)")
    parser.add_argument("--base-seed", type=int, default=2000, help="Seed awal")
    parser.add_argument("--tokens", type=int, default=2, help="Jumlah token 'T'")
    parser.add_argument("--power-ups", type=int, default=2, help="Jumlah power-up 'O'")
    parser.add_argument("--no-exit", action="store_true", help="Jangan pasang pintu keluar 'E'")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        seed = args.base_seed + i
        lines = generate_maze(
            rows=args.rows,
            cols=args.cols,
            seed=seed,
            num_tokens=args.tokens,
            num_power=args.power_ups,
            include_exit=not args.no_exit,
        )
        file_path = out_dir / f"g{i + 1:02d}.txt"
        file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Berhasil membuat {args.count} peta di {out_dir}")


if __name__ == "__main__":
    main()