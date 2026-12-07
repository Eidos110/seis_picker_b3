# M4 — Evaluasi Lengkap + Error Analysis

| | |
|---|---|
| **Milestone** | M4 — Eval Lengkap + Error Analysis (PRD v0.3 §6) |
| **Status** | ✅ Acceptance: `results/eval.md` + 3 figur. |
| **Tanggal** | 2026-12-07 |
| **Model** | B0 STA/LTA · B1 PhaseNet zero-shot · B2 EQTransformer zero-shot · **B3 PhaseNet fine-tuned** (M3 exp1-fix) |
| **Gold** | LOMO (PRD §4.2): B1/B3 ← EQT+GPD; B2 ← PhaseNet+GPD; B0 tanpa sirkularitas |
| **B3 checkpoint** | `checkpoints/M3/exp1-fix/best.pt` (epoch 1, split signature `0ece67aa2341…`) |

## Ringkasan eksekutif

B3 P F1@±0.2 = **0.750** vs B1 **0.754** (Δ -0.38 pp); B3 S F1@±0.2 = **0.784** vs B1 **0.753**.

- B3 vs B1 pada ±0.2 s: **-0.38 pp** (di dalam noise 197 window); S **+3.05 pp**; P@±0.1 **-0.30 pp**; MAE P **-0.1 ms**.
- B3 vs B0: **+50.6 pp** F1(P)@±0.2 → target §10 M3 lulus.
- Target §10: **M3 dan M4 lulus; M1 (≥0.80) dan M2 (≥+5 pp) tidak lulus** — dilaporkan apa adanya, bukan dipaksakan.
- Bin terlemah B3 adalah jarak **1.5–1.8°** (P F1 0.481, S F1 0.409, n=27); SNR/magnitudo tidak monoton dan bin SNR <10 dB hanya 16 window, jadi tidak ada klaim tren SNR yang kuat. Dari **50** kegagalan P, **20** hanya 0.15–0.25 s di luar toleransi, **14** di jarak >1.5°, dan **22** tidak dijelaskan metadata sederhana. Bucket `ambiguous` didominasi masalah S (**80.6%** reason terkait S), bukan catalog TauP.
- Centering check M3 (±2 s) menunjukkan B3 tidak memanfaatkan posisi P di 5 s; hasil tie bukan artefak window.

## Metode

- **LOMO**: setiap model dinilai pada gold yang dibangun *tanpa* model itu. B3 hanya dinilai pada gold_PhaseNet (197 window, 133 event; referensi = mean EQT+GPD). B2 hanya pada gold_EQTransformer (265 window, 170 event). B0 ditampilkan pada gold yang sama dengan B1/B3 dan B2 agar perbandingannya matched.
- **Pipeline identik M2/M3**: window 30 s tersimpan, `seisbench classify`, satu pick per fase (P tertinggi; S tertinggi setelah P+1 s), toleransi ±0.1/±0.2 s. B0 memakai STA/LTA 1 s/10 s dengan rasio ambang 8.0.
- **B0 di gold_PhaseNet**: P-only (S tidak dicoba).
- **PR curve**: kandidat pick diambil pada ambang rendah (0.01) lalu di-sweep pada ±0.2 s; titik operasi = **0.3 B1/B3** (default PhaseNet), **0.1 B2** (default EQTransformer), **8.0 B0** (rasio STA/LTA). Kurva B2 berasal dari gold_EQTransformer (n=265) sehingga tidak identik dengan kurva B1/B3; ini ditandai di figur.
- **By-event**: split by-event + unit test sudah ada dari M3 (`tests/test_split.py`, 8 test). Checkpoint B3 memverifikasi signature split; seluruh 133 event gold_PhaseNet **tidak** ada di training B3. CI 95% dihitung dengan **event-grouped bootstrap** (2000 resample event, bukan window).
- **Tidak ada tuning pada gold**: ambang operasi dan checkpoint dipilih sebelum evaluasi M4.

## Tabel utama — 4 model pada gold LOMO

| Model | Gold (LOMO) | n | P P | P R | P F1@0.1 | P F1@0.2 | P MAE | S P | S R | S F1@0.1 | S F1@0.2 | S MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 STA/LTA | gold_PhaseNet | 197 | 0.244 | 0.244 | 0.122 | **0.244** | 0.104 | — | — | — | — | — |
| B1 PhaseNet zero-shot | gold_PhaseNet | 197 | 0.762 | 0.746 | 0.590 | **0.754** | 0.065 | 0.853 | 0.675 | 0.578 | **0.753** | 0.065 |
| B3 PhaseNet fine-tuned | gold_PhaseNet | 197 | 0.754 | 0.746 | 0.587 | **0.750** | 0.065 | 0.826 | 0.746 | 0.608 | **0.784** | 0.064 |
| B0 STA/LTA | gold_EQTransformer | 265 | 0.242 | 0.241 | 0.155 | **0.242** | 0.084 | — | — | — | — | — |
| B2 EQTransformer zero-shot | gold_EQTransformer | 265 | 0.921 | 0.574 | 0.567 | **0.707** | 0.061 | 0.900 | 0.442 | 0.476 | **0.592** | 0.060 |

B2 dan B0@gold_EQTransformer memakai gold_EQTransformer (n=265), berbeda dari gold_PhaseNet yang dipakai B1/B3; angka B2 **tidak** boleh dibandingkan langsung dengan B1/B3. B0@gold_PhaseNet adalah pembanding matched untuk B1/B3.

## Stratifikasi SNR, jarak, magnitudo

Catatan: bin dengan n kecil (mis. magnitudo ≥5.5: 4 window; SNR <10: 16 window) bersifat indikatif, bukan kesimpulan.

### B0 STA/LTA — gold_PhaseNet
**SNR (dB)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-10 | 16 | 0.125 | 0.147 | — | — |
| 10-20 | 38 | 0.210 | 0.106 | — | — |
| 20-30 | 50 | 0.320 | 0.102 | — | — |
| ≥30 | 93 | 0.237 | 0.101 | — | — |

**Distance (deg)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-0.5 | 49 | 0.163 | 0.098 | — | — |
| 0.5-1 | 69 | 0.275 | 0.115 | — | — |
| 1-1.5 | 52 | 0.231 | 0.096 | — | — |
| 1.5-1.8 | 27 | 0.333 | 0.097 | — | — |

**Magnitude**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| <4.5 | 101 | 0.317 | 0.113 | — | — |
| 4.5-5 | 64 | 0.172 | 0.081 | — | — |
| 5-5.5 | 28 | 0.107 | 0.148 | — | — |
| ≥5.5 | 4 | 0.500 | 0.030 | — | — |

### B1 PhaseNet zero-shot — gold_PhaseNet
**SNR (dB)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-10 | 16 | 0.903 | 0.070 | 0.759 | 0.075 |
| 10-20 | 38 | 0.789 | 0.072 | 0.732 | 0.064 |
| 20-30 | 50 | 0.646 | 0.061 | 0.625 | 0.062 |
| ≥30 | 93 | 0.772 | 0.064 | 0.821 | 0.065 |

**Distance (deg)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-0.5 | 49 | 0.837 | 0.067 | 0.887 | 0.070 |
| 0.5-1 | 69 | 0.788 | 0.071 | 0.824 | 0.066 |
| 1-1.5 | 52 | 0.757 | 0.059 | 0.697 | 0.059 |
| 1.5-1.8 | 27 | 0.500 | 0.055 | 0.278 | 0.045 |

**Magnitude**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| <4.5 | 101 | 0.816 | 0.063 | 0.806 | 0.063 |
| 4.5-5 | 64 | 0.698 | 0.070 | 0.667 | 0.059 |
| 5-5.5 | 28 | 0.654 | 0.065 | 0.745 | 0.090 |
| ≥5.5 | 4 | 0.750 | 0.070 | 0.750 | 0.018 |

### B3 PhaseNet fine-tuned — gold_PhaseNet
**SNR (dB)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-10 | 16 | 0.903 | 0.066 | 0.710 | 0.072 |
| 10-20 | 38 | 0.789 | 0.072 | 0.740 | 0.067 |
| 20-30 | 50 | 0.620 | 0.059 | 0.731 | 0.064 |
| ≥30 | 93 | 0.778 | 0.065 | 0.843 | 0.062 |

**Distance (deg)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-0.5 | 49 | 0.837 | 0.062 | 0.878 | 0.068 |
| 0.5-1 | 69 | 0.788 | 0.069 | 0.844 | 0.067 |
| 1-1.5 | 52 | 0.757 | 0.065 | 0.775 | 0.060 |
| 1.5-1.8 | 27 | 0.481 | 0.059 | 0.409 | 0.047 |

**Magnitude**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| <4.5 | 101 | 0.802 | 0.061 | 0.837 | 0.066 |
| 4.5-5 | 64 | 0.714 | 0.072 | 0.701 | 0.055 |
| 5-5.5 | 28 | 0.643 | 0.064 | 0.778 | 0.084 |
| ≥5.5 | 4 | 0.750 | 0.077 | 0.750 | 0.022 |

### B0 STA/LTA — gold_EQTransformer
**SNR (dB)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-10 | 33 | 0.273 | 0.113 | — | — |
| 10-20 | 47 | 0.301 | 0.092 | — | — |
| 20-30 | 66 | 0.288 | 0.073 | — | — |
| ≥30 | 119 | 0.185 | 0.076 | — | — |

**Distance (deg)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-0.5 | 55 | 0.145 | 0.051 | — | — |
| 0.5-1 | 114 | 0.246 | 0.081 | — | — |
| 1-1.5 | 75 | 0.269 | 0.093 | — | — |
| 1.5-1.8 | 21 | 0.381 | 0.105 | — | — |

**Magnitude**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| <4.5 | 145 | 0.304 | 0.080 | — | — |
| 4.5-5 | 76 | 0.224 | 0.088 | — | — |
| 5-5.5 | 38 | 0.053 | 0.095 | — | — |
| ≥5.5 | 6 | 0.167 | 0.150 | — | — |

### B2 EQTransformer zero-shot — gold_EQTransformer
**SNR (dB)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-10 | 33 | 0.654 | 0.068 | 0.625 | 0.053 |
| 10-20 | 47 | 0.528 | 0.070 | 0.444 | 0.062 |
| 20-30 | 66 | 0.692 | 0.072 | 0.489 | 0.067 |
| ≥30 | 119 | 0.792 | 0.052 | 0.684 | 0.059 |

**Distance (deg)**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| 0-0.5 | 55 | 0.902 | 0.049 | 0.871 | 0.057 |
| 0.5-1 | 114 | 0.713 | 0.063 | 0.636 | 0.057 |
| 1-1.5 | 75 | 0.545 | 0.069 | 0.319 | 0.081 |
| 1.5-1.8 | 21 | 0.600 | 0.076 | 0.167 | 0.045 |

**Magnitude**

| Bin | n | P F1@0.2 | P MAE | S F1@0.2 | S MAE |
|---|---|---|---|---|---|
| <4.5 | 145 | 0.714 | 0.054 | 0.609 | 0.062 |
| 4.5-5 | 76 | 0.734 | 0.063 | 0.638 | 0.057 |
| 5-5.5 | 38 | 0.667 | 0.078 | 0.491 | 0.058 |
| ≥5.5 | 6 | 0.286 | 0.195 | 0.000 | — |



## Figur

1. **Kurva PR** — P dan S, titik operasi ditandai.
   ![](../docs/figures/M4_pr_curves.png)
2. **Distribusi residual** — signed residual (pred − ref) pada |res| ≤ 0.5 s.
   ![](../docs/figures/M4_residuals.png)
3. **Error per SNR bin** — error rate = 1 − F1@±0.2 s; makin rendah makin baik.
   ![](../docs/figures/M4_error_by_snr.png)

Catatan PR B2: titik operasi headline adalah default EQTransformer **0.1** (konsisten dengan M2). Sweep pada gold_EQTransformer menunjukkan F1@±0.2 = 0.707 pada 0.1 dan 0.775 pada 0.05; angka 0.05 **tidak** dipakai sebagai headline — itu hanya karakteristik kurva PR, bukan tuning pada gold.

## By-event dan ketidakpastian

| Model | Gold | Events | P F1@0.2 [95% CI] | S F1@0.2 [95% CI] |
|---|---|---|---|---|
| B0 STA/LTA | gold_PhaseNet | 133 | 0.244 [0.184, 0.306] | — |
| B1 PhaseNet zero-shot | gold_PhaseNet | 133 | 0.754 [0.686, 0.816] | 0.753 [0.683, 0.816] |
| B3 PhaseNet fine-tuned | gold_PhaseNet | 133 | 0.750 [0.682, 0.811] | 0.784 [0.721, 0.842] |
| B2 EQTransformer zero-shot | gold_EQTransformer | 170 | 0.707 [0.643, 0.763] | 0.592 [0.520, 0.656] |

Event-grouped bootstrap (2000×) menunjukkan setengah-lebar CI **±6–7 pp** untuk P dan S (total ~12–14 pp). Selisih B3−B1 (+0.25 pp) jauh di dalam CI → **tidak signifikan**. Ini konsisten dengan kesimpulan M3 (R4).

## Error analysis B3 (gold_PhaseNet)

B3 gagal (miss atau |error| > 0.2 s) pada:

| Phase | Failures | Missed | Wrong >0.2 | SNR <10 | Dist >1.5 | Mag <4.5 | Ref borderline | Near tol. | Unexplained |
|---|---|---|---|---|---|---|---|---|---|
| P | 50 | 2 | 48 | 2 | 14 | 20 | 0 | 20 | 22 |
| S | 50 | 19 | 31 | 5 | 18 | 19 | 10 | 6 | 17 |

Kategori bersifat **non-exclusive** (satu window bisa masuk beberapa kategori). "Unexplained" = tidak ada tag SNR/jarak/magnitudo/reference-borderline. Itu bukan berarti tanpa sebab: metadata yang tersedia tidak menangkapnya; kandidat yang tersisa adalah onset lemah, interferensi coda, atau polaritas — perlu inspeksi waveform (bahan M6/blog), bukan klaim bahwa model gagal tanpa alasan.

### Matriks benar/salah B3 vs B1

| Phase | Both OK | B3 only | B1 only | Both fail |
|---|---|---|---|---|
| P | 144 | 3 | 3 | 47 |
| S | 132 | 15 | 1 | 49 |

### Contoh window gagal (B3)

| Event | Station | Phase | Dist | SNR | Mag | Ref (s) | B3 (s) | B3 err | B1 err | Tags |
|---|---|---|---|---|---|---|---|---|---|---|
| us100032c5 | BKOR | P | 1.68 | 9.1 | 4.4 | 4.99 | 5.22 | 0.23 | 0.24 | low_snr, far, small_magnitude, near_tolerance |
| us100032c5 | BKOR | S | 1.68 | 9.1 | 4.4 | 25.52 | 25.26 | 0.26 | — | low_snr, far, small_magnitude |
| us100035cx | TL1B | S | 1.22 | 15.0 | 4.0 | 26.32 | 25.58 | 0.74 | — | small_magnitude, reference_borderline |
| us10001uqz | NOMU | S | 0.71 | 25.0 | 4.1 | 16.55 | — | — | — | small_magnitude, missed |
| us10001uqz | LEGO | P | 1.25 | 28.1 | 4.1 | 5.00 | 4.78 | 0.22 | 0.22 | small_magnitude, near_tolerance |
| usp000fz8k | PPNG | P | 0.49 | 38.2 | 4.9 | 5.00 | 5.20 | 0.20 | 0.21 | near_tolerance |

Referensi waktu dalam detik relatif terhadap awal window. Tag: `low_snr` (<10 dB), `far` (>1.5°), `small_magnitude` (<4.5), `reference_borderline` (spread pasangan EQT–GPD >0.12 s), `missed`, `near_tolerance` (0.15–0.25 s).

### Ketidakpastian referensi dan bias konsensus (§4.3)

Gold_PhaseNet dibangun dari **konsensus EQT+GPD**, bukan pick analis:
- Offset referensi P terhadap arrival TauP: median 0.00 s, p10–p90 [-2.00, 1.05], 35.5% > 1 s.
- Offset referensi S terhadap TauP: median 0.01 s, p10–p90 [-2.37, 2.10], 59.9% > 1 s.
- Spread pasangan EQT–GPD: P median 0.010 s (maks 0.150); S median 0.070 s (maks 0.150). 5.1% P dan 15.7% S berada >0.12 s (dekat toleransi 0.15).

> "QC otomatis tidak menggantikan validasi ahli. Konsensus model cenderung menyetujui
> kesalahan sistematis bersama (bias bersama). Mitigasi: physics gates, bucket ambiguous
> dilaporkan terbuka, dan LOMO untuk evaluasi. Ini limitasi yang diketahui, bukan klaim
> kualitas label setara kurasi manusia." — PRD §4.3

Offset referensi terhadap TauP **bukan bukti error** (TauP sendiri punya bias 1-D multi-detik, M1), tetapi menunjukkan label emas adalah konsensus model, bukan kebenaran. Karena itu angka F1 di atas harus dibaca sebagai *agreement dengan konsensus EQT+GPD*, bukan akurasi terhadap pick analis.

## Bucket ambiguous — layak dicermati

**3,582** window dari **615** event; tidak dipakai untuk metrik headline (PRD §4.1), tetapi disimpan di `data/ambiguous.h5` dan manifest.

**Alasan (reasons):**

| Reason | Windows |
|---|---|
| s_disagree | 842 |
| missing_s + p_disagree | 820 |
| missing_s | 605 |
| p_disagree + s_disagree | 470 |
| p_disagree | 345 |
| cross_model_disagree | 328 |
| missing_p + missing_s | 123 |
| missing_p + s_disagree | 27 |
| missing_p | 22 |

- Kategori: S-related 2,887, P-related 367, cross-model (both phases) 328.
- **1,775** window punya ≥1 pasangan model yang setuju di P (≤0.15 s), tetapi **700** punya pasangan S; **1,440** tidak punya pasangan di fase mana pun. Artinya ambiguitas didominasi **S**, bukan P.
- Distribusi SNR: 0-10 874, 10-20 933, 20-30 829, 30+ 946. Distribusi magnitudo: 4.5-5 1,024, 5-5.5 593, <4.5 1,679, >=5.5 286.
- **Layak dicermati**: (a) window dengan P setuju tetapi S tidak — kandidat untuk audit S, bukan P; (b) window `missing_s` — kemungkinan model melewatkan S pada jarak/SNR ekstrem; (c) window M≥5 atau SNR<10 (irisan keduanya 104 window) — tail sulit yang tidak boleh dibuang diam-diam. Promosi ke gold membutuhkan QC yang lebih kuat/manual, yang di luar scope v0.3.

**Contoh:**

| Event | Station | Reasons | Dist | SNR | Mag | P offsets (s) | S offsets (s) |
|---|---|---|---|---|---|---|---|
| us10001l8d | MELO | s_disagree | 0.85 | 18.6 | 4.0 | ph=-1.10 / eq=-0.99 / gp=-1.00 | ph=— / eq=1.08 / gp=1.27 |
| us10001nmp | MELO | missing_s + p_disagree | 1.77 | 37.9 | 4.3 | ph=0.23 / eq=— / gp=-0.00 | ph=— / eq=— / gp=-19.38 |
| us10001uqz | MALK | cross_model_disagree | 0.35 | 36.0 | 4.1 | ph=-5.57 / eq=-5.00 / gp=-5.50 | ph=-8.38 / eq=-8.42 / gp=-9.15 |

Contoh ketiga (`cross_model_disagree`) memperlihatkan mekanisme yang dijaga aturan "same pair": P setuju pada pasangan **PN–GPD** (selisih 0.07 s), S setuju pada **PN–EQT** (selisih 0.04 s), tetapi tidak ada satu pasangan yang memenuhi kedua fase. Gold mensyaratkan satu pasangan yang sama untuk P dan S; karena itu window ini ambiguous, bukan gold — meskipun secara terpisah P dan S masing-masing "terlihat setuju".

## Target §10 — lulus/tidak apa adanya

| # | Criterion | Value | Status |
|---|---|---|---|
| M1 | B3 F1(P)@0.2 ≥ 0.80 | 0.750 | ❌ FAIL |
| M2 | B3 − B1 ≥ +5 pp | -0.38 pp | ❌ FAIL |
| M3 | B3 − B0 ≥ +15 pp | +50.63 pp | ✅ PASS |
| M4 | B3 P MAE ≤ 0.25 s | 0.065 s | ✅ PASS |
| M5 | p95 ≤ 1 s/window | — | Out of scope (M5) |

Catatan koreksi: `exp1`/`exp2` M3 yang lama **diinvalidasi** oleh bug urutan kanal (training ZNE vs inference ENZ). B3 di laporan ini adalah `exp1-fix` yang dilatih pada ENZ; ringkasan bukti ada di [`M3-results.md`](M3-results.md), arsip rinci tidak dipublikasikan.

Catatan: M5 (serving p95) adalah milestone M5, bukan M4; tidak diklaim di sini.

## Limitasi

- Gold adalah **konsensus model**, bukan analis. LOMO menghapus sirkularitas diri, bukan bias bersama. Angka F1 = agreement dengan konsensus.
- n gold kecil (197/265) dan bin stratifikasi sebagian sangat kecil; CI event-grouped memperlebar ketidakpastian.
- B3 hanya dinilai pada gold_PhaseNet; B2 pada gold_EQT. Tidak ada klaim peringkat antar-gold.
- B0 adalah STA/LTA sederhana P-only; kurva PR B0 memakai rasio STA/LTA sebagai confidence, bukan probabilitas terkalibrasi.
- Bucket ambiguous tidak bisa dipakai untuk metrik karena tidak punya referensi yang disepakati; analisisnya deskriptif.
- B3 exp1 dipilih dari M3 (bukan tuning M4); exp2 dilaporkan sebagai pembanding.

## Artefak

| Artefak | Path |
|---|---|
| Laporan ini | `results/eval.md` |
| Metrik mesin | `results/M4-metrics.json` |
| Figur PR | `docs/figures/M4_pr_curves.png` |
| Figur residual | `docs/figures/M4_residuals.png` |
| Figur error/SNR | `docs/figures/M4_error_by_snr.png` |
| Cache kandidat | `data/tmp/m4_candidates.json` (gitignored) |
| Checkpoint B3 | `checkpoints/M3/exp1/best.pt` |
| Laporan M2/M3 | `results/M2-results.md`, `results/M3-results.md` |
| QC report | `reports/qc_report.md` |

Reproduksi: `make m4` (menulis ulang `results/eval.md`, `results/M4-metrics.json`, dan 3 figur).
