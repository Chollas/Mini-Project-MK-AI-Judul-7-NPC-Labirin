Draf Evaluasi Etika dan Dampak Sosial - NPC Game Labirin
Dokumen ini memetakan kriteria etis utama beserta mitigasi teknis yang sudah diterapkan pada modul src/llm/. Uji kuantitatif lengkap akan dilengkapi pada M4–M5.

1. Keselamatan & Moderasi Konten Generatif
   Risiko: LLM berpotensi menghasilkan kata kasar, unsur SARA, atau respons terlalu panjang.
   Mitigasi (src/llm/moderator.py): Aturan ketat di SYSTEM_PROMPT, pembersihan markdown code fence, validasi objek JSON wajib berisi kunci dialog, batas maksimal 2 kalimat dan 240 karakter, filter BLOCKED_WORDS dengan word boundary, normalisasi ekspresi, dan fallback otomatis ke FALLBACK_DIALOGS.
2. Keandalan & Pencegahan Halusinasi
   Risiko: API lambat (timeout), JSON rusak, atau halusinasi koordinat palsu yang menyesatkan pemain.
   Mitigasi (src/llm/dialogue.py, src/llm/moderator.py): Navigasi inti terpisah 100% di src/planners/ sehingga game loop tidak pernah macet. Timeout API dibatasi 2,0 detik (timeout/api_error langsung pindah ke fallback), ditambah regex pendeteksi pola koordinat palsu (coord_hallucination).
3. Privasi Data & Transparansi AI
   Risiko: Kebocoran data pribadi ke API pihak ketiga dan ketidakjelasan asal teks dialog.
   Mitigasi (src/llm/prompts.py, src/llm/gemini_client.py, UI Pygame): Payload prompt hanya mengirim metadata sintetis (event_type, mode, planner, jarak Manhattan, k_power, ticks). Kunci GEMINI_API_KEY hanya dibaca dari environment variable atau .env lokal. Panel game membedakan jelas label sumber dialog (OFFLINE / GEMINI).
