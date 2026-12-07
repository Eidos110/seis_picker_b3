# M2 Results — Baselines on LOMO Gold

| | |
|---|---|
| **Milestone** | M2 — Baseline & Metrik Pertama (PRD v0.3) |
| **Status** | ✅ Tabel baseline tersimpan; M3 belum dimulai |
| **Tanggal** | 2026-12-04 |

## Ringkasan

- B1 PhaseNet zero-shot: P F1@±0.2 = **0.754** (n=197), S F1@±0.2 = **0.753**
- B2 EQTransformer zero-shot: P F1@±0.2 = **0.707** (n=265), S F1@±0.2 = **0.592**
- B0 STA/LTA on the PhaseNet LOMO gold: P F1@±0.2 = **0.244** (n=197); B0 is P-only (S not attempted).
- GPD (bonus, not a headline model): P F1@±0.2 = **0.764** (n=321)

## LOMO gold sets (anti-circularity, PRD §4.2)

| Evaluated model | Gold built from | n |
|---|---|---:|
| PhaseNet (B1) | EQTransformer + GPD | 197 |
| EQTransformer (B2) | PhaseNet + GPD | 265 |
| GPD (bonus) | PhaseNet + EQTransformer | 321 |

A model **never** evaluates a gold set it helped build. Reference P/S times are the mean of the two non-evaluated models' M1 QC picks; the unit test `test_lomo_...` enforces this structurally.

## Tabel utama (siap copy ke README)

| Model | Gold eval (LOMO) | n | P F1@0.1 | P F1@0.2 | P MAE | S F1@0.1 | S F1@0.2 | S MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 STA/LTA | gold_PhaseNet | 197 | 0.122 | 0.244 | 0.104 | — | — | — |
| B1 PhaseNet | gold_PhaseNet | 197 | 0.590 | 0.754 | 0.065 | 0.578 | 0.753 | 0.065 |
| B0 STA/LTA | gold_EQTransformer | 265 | 0.155 | 0.242 | 0.084 | — | — | — |
| B2 EQTransformer | gold_EQTransformer | 265 | 0.567 | 0.707 | 0.061 | 0.476 | 0.592 | 0.060 |
| B0 STA/LTA | gold_GPD | 321 | 0.128 | 0.237 | 0.095 | — | — | — |
| GPD (bonus) | gold_GPD | 321 | 0.690 | 0.764 | 0.043 | 0.326 | 0.538 | 0.091 |

B0 is shown on each model's LOMO set so its comparison is matched; B1/B2 are only shown on the gold set built without them.

## P-phase metrics (precision / recall / F1)

| Model | Gold set | n | P@0.1 | R@0.1 | F1@0.1 | P@0.2 | R@0.2 | F1@0.2 | MAE@0.2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 STA/LTA | gold_PhaseNet | 197 | 0.122 | 0.122 | 0.122 | 0.244 | 0.244 | 0.244 | 0.104 |
| B1 PhaseNet | gold_PhaseNet | 197 | 0.596 | 0.584 | 0.590 | 0.762 | 0.746 | 0.754 | 0.065 |
| B0 STA/LTA | gold_EQTransformer | 265 | 0.155 | 0.155 | 0.155 | 0.242 | 0.241 | 0.242 | 0.084 |
| B2 EQTransformer | gold_EQTransformer | 265 | 0.739 | 0.460 | 0.567 | 0.921 | 0.574 | 0.707 | 0.061 |
| B0 STA/LTA | gold_GPD | 321 | 0.128 | 0.128 | 0.128 | 0.237 | 0.237 | 0.237 | 0.095 |
| GPD (bonus) | gold_GPD | 321 | 0.691 | 0.689 | 0.690 | 0.766 | 0.763 | 0.764 | 0.043 |

## S-phase metrics (precision / recall / F1)

| Model | Gold set | n | S@0.1 | R@0.1 | F1@0.1 | S@0.2 | R@0.2 | F1@0.2 | MAE@0.2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 STA/LTA | gold_PhaseNet | 197 | — | — | — | — | — | — | — |
| B1 PhaseNet | gold_PhaseNet | 197 | 0.654 | 0.518 | 0.578 | 0.853 | 0.675 | 0.753 | 0.065 |
| B0 STA/LTA | gold_EQTransformer | 265 | — | — | — | — | — | — | — |
| B2 EQTransformer | gold_EQTransformer | 265 | 0.723 | 0.355 | 0.476 | 0.900 | 0.442 | 0.592 | 0.060 |
| B0 STA/LTA | gold_GPD | 321 | — | — | — | — | — | — | — |
| GPD (bonus) | gold_GPD | 321 | 0.327 | 0.324 | 0.326 | 0.541 | 0.536 | 0.538 | 0.091 |

## Stratifikasi F1@±0.2

### B1 PhaseNet@gold_PhaseNet

| SNR bin (dB) | n | P F1 | S F1 |
|---|---:|---:|---:|
| 0-10 | 16 | 0.903 | 0.759 |
| 10-20 | 38 | 0.789 | 0.732 |
| 20-30 | 50 | 0.646 | 0.625 |
| 30-999 | 93 | 0.772 | 0.821 |

| Distance bin (deg) | n | P F1 | S F1 |
|---|---:|---:|---:|
| 0-0.5 | 49 | 0.837 | 0.887 |
| 0.5-1 | 69 | 0.788 | 0.824 |
| 1-1.5 | 52 | 0.757 | 0.697 |
| 1.5-1.8 | 27 | 0.500 | 0.278 |

### B2 EQTransformer@gold_EQTransformer

| SNR bin (dB) | n | P F1 | S F1 |
|---|---:|---:|---:|
| 0-10 | 33 | 0.654 | 0.625 |
| 10-20 | 47 | 0.528 | 0.444 |
| 20-30 | 66 | 0.692 | 0.489 |
| 30-999 | 119 | 0.792 | 0.684 |

| Distance bin (deg) | n | P F1 | S F1 |
|---|---:|---:|---:|
| 0-0.5 | 55 | 0.902 | 0.871 |
| 0.5-1 | 114 | 0.713 | 0.636 |
| 1-1.5 | 75 | 0.545 | 0.319 |
| 1.5-1.8 | 21 | 0.600 | 0.167 |

### B0@gold_PhaseNet

| SNR bin (dB) | n | P F1 | S F1 |
|---|---:|---:|---:|
| 0-10 | 16 | 0.125 | — |
| 10-20 | 38 | 0.210 | — |
| 20-30 | 50 | 0.320 | — |
| 30-999 | 93 | 0.237 | — |

| Distance bin (deg) | n | P F1 | S F1 |
|---|---:|---:|---:|
| 0-0.5 | 49 | 0.163 | — |
| 0.5-1 | 69 | 0.275 | — |
| 1-1.5 | 52 | 0.231 | — |
| 1.5-1.8 | 27 | 0.333 | — |

## Figures

- [P/S F1@±0.2 per model](../docs/figures/M2_f1_by_model.png)
- [P/S residual distributions](../docs/figures/M2_residuals.png)
- [P F1 by SNR and distance](../docs/figures/M2_stratified.png)

## Metode singkat

- **B0:** 60 s re-downloaded gold windows, 1–20 Hz Butterworth, STA 1 s / LTA 10 s, P on vertical, S on horizontal energy; causal LTA with 15 s pre-P.
- **B1:** PhaseNet `original` zero-shot on the stored 30 s gold window.
- **B2:** EQTransformer `original` zero-shot on the stored 30 s gold window zero-padded symmetrically to 60 s (native EQT length).
- **GPD:** zero-shot on the stored 30 s window, stride 0.5 s (bonus).
- **Matching:** one prediction per phase/window; tolerance ±0.1 s and ±0.2 s; precision/recall/F1; MAE over matched picks at ±0.2 s.

## Keterbatasan

- Gold references are **model consensus**, not analyst picks. LOMO removes self-evaluation but cannot remove shared model bias.
- B2 uses a zero-padded 60 s copy; real 60 s data would likely be better. B1/B2 use stored 30 s windows; B0 uses re-downloaded 60 s.
- B0 is a simple, untuned STA/LTA baseline; its S detector is deliberately naive and can trigger on P coda.
- Gold sets are small (197/265/321); treat differences of a few points as indicative, not conclusive.

## Acceptance (PRD §6 M2)

- [x] B0, B1, B2 evaluated on gold eval (LOMO where applicable)
- [x] P/R/F1 @ ±0.1 s & ±0.2 s + MAE
- [x] Stratifikasi SNR/jarak + 3 figur
- [x] `results/M2-results.md` + `results/M2-metrics.json`
- [ ] **M3 belum dimulai**

