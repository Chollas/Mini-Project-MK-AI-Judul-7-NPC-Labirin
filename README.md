# NPC Game Labirin

Game labirin 2D berbasis Python dan Pygame dengan karakter non-pemain (NPC) adaptif yang dapat beralih antara mode mengejar (`CHASE`) dan menghindari (`EVADE`). Proyek ini membandingkan beberapa algoritma *pathfinding*, menambahkan *meta-planner* adaptif (`MIXED`), mengintegrasikan dialog kontekstual opsional melalui Gemini API (dengan *fallback* statis aman), serta menyediakan evaluasi *headless* ke format CSV.

> **Mata Kuliah:** Kecerdasan Artifisial (52336), Semester Ganjil 2026/2027  
> **Program Studi:** Ilmu Komputer, Universitas Pertamina  
> **Topik:** Topik 7 - NPC Game Labirin

---

## Anggota Kelompok
| No. | Nama | NIM | Peran |
| :--- | :--- | :--- | :--- |
| 1 | Khalish Radifan Hariananda | 105225014 | Project Lead & Algorithm Engineer |
| 2 | Rasya Raihannabil | 105225019 | LLM Engineer & Ethics & Documentation |
| 3 | Muhamad Fahry Rahman | 105225025 | Data & Evaluation Engineer |

---

## Fitur Utama
- **Planner NPC Lengkap:** Mendukung `ASTAR`, `GREEDY`, `BFS`, `DFS`, `UCS`, dan **`MIXED`** (memilih algoritma secara kontekstual berdasarkan jarak Manhattan, mode `CHASE`/`EVADE`, rotasi ringan, serta deteksi *anti-ping-pong* dengan *reset* riwayat tiap ronde).
- **Level Selector Langsung di UI:** Pindah peta langsung dari dalam game melalui klik grid tombol di panel samping atau *shortcut* `[` dan `]`, otomatis me-reset ronde dan *state* `MIXED`.
- **Auto-Fit Layar Otomatis:** Ukuran sel (`tile_size`) dihitung otomatis berdasarkan batas papan (`--max-board-w` dan `--max-board-h`) agar peta besar seperti `31×31` tetap muat rapi bersama panel samping.
- **Dialog NPC Kontekstual:** Mendukung mode `OFFLINE` (default, aman tanpa API key) dan mode `GEMINI` (`--llm`) saat terjadi transisi *state* permainan.
- **Evaluasi Headless & Telemetri CSV:** Skrip `eval/run_eval.py` merekam metrik `found`, `timed_out`, `path_cost`, `nodes_expanded`, `elapsed_ms`, `first_action`, dan `mixed_algo` ke `eval/results.csv`.

---

## Struktur Proyek
```text
np-game-labirin/
├── data/
│   └── maps/             # Koleksi peta labirin .txt (s01.txt - s20.txt)
├── eval/
│   ├── run_eval.py       # Runner evaluasi headless lintas peta & planner
│   └── results.csv       # Hasil telemetri evaluasi (dihasilkan otomatis)
├── scripts/              # Skrip bantu proyek
├── src/
│   ├── env/
│   │   └── maze.py       # Validasi grid peta, aturan gerak, & state permainan
│   ├── llm/
│   │   ├── dialogue.py   # Generator dialog NPC, moderasi, & fallback offline
│   │   └── gemini_client.py # Klien API Gemini (opsional saat --llm)
│   ├── planners/
│   │   ├── astar.py      # A* (f(n) = g(n) + h(n))
│   │   ├── greedy.py     # Greedy Best-First Search (f(n) = h(n))
│   │   ├── baseline.py   # BFS, DFS, UCS
│   │   ├── base.py       # PlanResult & heuristik Manhattan
│   │   └── mixed.py      # Meta-planner adaptif MIXED & anti-ping-pong
│   └── main.py           # Loop Pygame, auto-fit, level selector, & HUD
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Instalasi
Pastikan Python 3.10+ sudah terpasang. Buka terminal PowerShell di folder *root* proyek (`np-game-labirin`):

```powershell
# 1. Buat virtual environment lokal (.venv)
python -m venv .venv

# 2. (Jika PowerShell memblokir script aktivasi)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Aktifkan virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Install dependensi
pip install -U pip
pip install -r requirements.txt
```
*(Jika `requirements.txt` belum lengkap, install manual dengan `pip install pygame-ce google-genai`.)*

> **Catatan:** Kamu juga bisa menjalankan perintah tanpa mengaktifkan `.venv` dengan memanggil interpreter-nya langsung: `.\.venv\Scripts\python.exe -m src.main`.

---

## Cara Menjalankan Game

```powershell
# Mode default (auto-fit layar aktif, dialog offline)
python -m src.main --map data/maps/s01.txt

# Peta besar dengan batas papan kustom (opsional)
python -m src.main --map data/maps/s16.txt --max-board-w 800 --max-board-h 640

# Menggunakan fallback default map bawaan (tanpa file eksternal)
python -m src.main --map ""

# Mode Gemini API (opsional, untuk dialog LLM dinamis)
$env:GEMINI_API_KEY="API_KEY_KAMU"
python -m src.main --map data/maps/s01.txt --llm
```

---

## Kontrol di Dalam Game
| Kontrol | Fungsi |
| :--- | :--- |
| `WASD` / Panah | Gerak pemain (1 *tick* per input) |
| `Tab` | Ganti *planner* (`ASTAR` → `GREEDY` → `BFS` → `DFS` → `UCS` → `MIXED`) |
| Klik tombol level / `[` / `]` | Pindah peta langsung & *reset* ronde + *state* `MIXED` |
| `G` | *Toggle* *overlay* jalur NPC |
| `R` | *Reset* ronde pada peta aktif |
| `Esc` | Keluar dari game |

---

## Evaluasi Headless
Untuk memeriksa sintaks dan menjalankan evaluasi lintas seluruh peta dan *planner*:

```powershell
python -m py_compile src\planners\mixed.py src\main.py eval\run_eval.py
python -m eval.run_eval
```

- Untuk 20 peta × 5 *baseline/heuristik*, output awal menghasilkan **100 baris**; setelah menambahkan `MIXED` (6 *planner*), output menghasilkan **120 baris** di `eval/results.csv`.
- **Contoh Ringkasan Hasil Awal (5 Planner, 20 Peta, 0 Timeout):**

| Planner | Runs | Found | Timeout | Avg Cost | Avg Nodes | Avg ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ASTAR` | 20 | 19 | 0 | 31.58 | 62.35 | 0.133 |
| `GREEDY` | 20 | 19 | 0 | 36.95 | 39.50 | 0.074 |
| `BFS` | 20 | 19 | 0 | 31.58 | 133.80 | 0.193 |
| `DFS` | 20 | 19 | 0 | 70.21 | 82.30 | 0.121 |
| `UCS` | 20 | 19 | 0 | 31.58 | 133.80 | 0.243 |

- *Catatan:* Peta tanpa jalur valid ke tujuan (sehingga hasil `Found` bernilai `19/20`) tetap tercatat aman dengan `found=False` dan tidak memicu *timeout*.

---

## Catatan Format Peta & Kebersihan Repo
- Setiap baris pada file `.txt` di `data/maps/` wajib memiliki panjang karakter yang seragam (contoh: `s15.txt` menggunakan grid `21×21`).
