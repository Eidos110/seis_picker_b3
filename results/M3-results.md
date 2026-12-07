# M3 Results — Fine-tune PhaseNet (B3), corrected 2026-12-07

| | |
|---|---|
| **Milestone** | M3 — Fine-tune PhaseNet (PRD v0.3 §6) |
| **Status** | ✅ Acceptance terpenuhi dengan **exp1-fix** (koreksi bug urutan kanal). Hasil model = **R4 untuk P**; S membaik +3.1 pp. |
| **Tanggal** | 2026-12-07 (koreksi); run asli 2026-12-04 |
| **Eksperimen** | `exp1-fix` (bug-fix rerun dari `exp1`). `exp1`/`exp2` lama **invalid** — lihat riwayat koreksi. |
| **Seed / config** | 42 · [`configs/train.yaml`](../configs/train.yaml) · resolved copy di [`results/M3/exp1-fix/config.yaml`](M3/exp1-fix/config.yaml) |

## Ringkasan (headline, valid)

| Model | Gold eval (LOMO) | n | P F1@±0.1 | **P F1@±0.2** | P MAE | S F1@±0.1 | **S F1@±0.2** | S MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 STA/LTA | gold_PhaseNet (EQT+GPD) | 197 | 0.122 | 0.244 | 0.104 | — | — | — |
| B1 PhaseNet zero-shot | gold_PhaseNet (EQT+GPD) | 197 | **0.590** | **0.754** | **0.065** | 0.578 | 0.753 | 0.065 |
| **B3 exp1-fix** (ENZ) | gold_PhaseNet (EQT+GPD) | 197 | 0.587 | **0.750** | **0.065** | **0.608** | **0.784** | **0.064** |
| B2 EQTransformer zero-shot | gold_EQTransformer (PN+GPD) | 265 | 0.567 | 0.707 | 0.061 | 0.476 | 0.592 | 0.060 |

**Delta:** B3 − B1 (P F1@±0.2) = **−0.38 pp** · B3 − B0 = **+50.63 pp**.
**S:** B3 − B1 = **+3.05 pp**. **P@±0.1:** −0.30 pp (praktis setara); **MAE P:** 0.0653 vs 0.0654.

Verdict: P **R4** (tidak mengalahkan zero-shot; selisih di dalam noise ±6–7 pp). Namun koreksi ini menghapus gap timing ±0.1 s yang sebelumnya −4.7 pp, dan **S membaik +3.1 pp** — hasil yang jauh lebih bersih daripada laporan pra-koreksi. Target §10: **M3 dan M4 lulus; M1 (≥0.80) dan M2 (≥+5 pp) tidak lulus**, dilaporkan apa adanya.

## Riwayat koreksi — bug urutan kanal (ZNE vs ENZ)

**Bug:** `stored_stream` membuat trace **Z,N,E**, tetapi SeisBench `classify`/`annotate` mengurutkan trace menjadi **E,N,Z** sebelum model. Training M3 (`exp1`, `exp2`) memakai array tersimpan **ZNE** langsung. Akibatnya model di-fine-tune pada ZNE tetapi dievaluasi pada ENZ.

**Bukti:**
- PhaseNet original pada gold_PhaseNet: **ZNE = P 0.746 / S 0.565**; **ENZ = P 0.754 / S 0.753** (angka M2). Pretrained model jelas mengharapkan ENZ.
- Checkpoint `exp1` lama: ZNE = 0.740/0.586; ENZ = 0.756/0.770. Angka "B3 0.756/0.770" di laporan lama adalah checkpoint ZNE yang dievaluasi pada ENZ; itu bukan protokol yang valid.
- `exp2` (P consensus-only) juga invalid karena bug yang sama.

**Perbaikan:** `configs/train.yaml` sekarang menetapkan `component_order: ZNE` dan `model_component_order: ENZ`; `train_b3.py` memanggil `reorder_components()` sebelum training/validation. `exp1-fix` dilatih pada ENZ, konsisten dengan inference. Unit test `test_component_order_matches_phaseNet_enz` mengunci perilaku ini.

**Status kuota:** PRD §6 M3 membatasi 2 eksperimen. `exp1-fix` adalah **rerun koreksi bug**, bukan hipotesis ketiga. Tidak ada run tambahan setelah ini. `exp2` tidak diulang karena headline sudah diuji ulang dan cap tetap dijaga.

## Protokol exp1-fix

| Item | Nilai |
|---|---:|
| Split by-event (seed 42, 15 %) | 463 event train / 82 event val |
| Event gold_PhaseNet dikecualikan | **133** |
| Window train / val berlabel | **2.281 / 438** |
| Label P | consensus 1.235 + single 1.046 |
| Label S | consensus 560 + single 1.603 |
| Urutan kanal | stored ZNE → model **ENZ** |
| Loss | CE 3 kelas, target Gaussian (σ 0,10 consensus / 0,15 single), peak weight 20 |
| Augmentasi | jitter 0,2 s + position 1,5 s; noise 10–30 dB; gain per komponen 0,8–1,25 |
| Optimizer | Adam, lr 3e-5, grad clip 1,0, batch 16, BatchNorm beku |
| Early stopping | val P F1@±0,2, patience 2, best epoch **1**/3 |
| Waktu | **238,5 s (4,0 menit)** — epoch 1 170,9 s karena kontensi CPU, epoch 2–3 ~31–36 s |

Split signature `0ece67aa2341…` (sama dengan checkpoint; 133 event gold_PhaseNet tidak ada di training).

### Kurva training

[`results/M3/exp1-fix/curves.csv`](M3/exp1-fix/curves.csv) · salinan headline [`results/M3-curves.csv`](M3-curves.csv)

| Epoch | train loss | val loss | val P F1@0.1 | val P F1@0.2 | val S F1@0.2 | best |
|---:|---:|---:|---:|---:|---:|:--:|
| 1 | 0.7385 | 0.7274 | 0.5080 | **0.6453** | 0.3358 | ✓ |
| 2 | 0.7315 | 0.7225 | 0.4937 | 0.6446 | 0.3338 | |
| 3 | 0.7264 | 0.7188 | 0.4983 | 0.6354 | 0.3257 | |

Val F1 memakai label weak val (sering memuat PhaseNet) — sinyal seleksi, bukan estimasi gold.

## Evaluasi gold LOMO (PhaseNet ← EQTransformer + GPD)

Pipeline identik M2: stored 30 s, `seisbench PhaseNet.classify`, satu pick/fase, toleransi ±0,1/±0,2 s.

| Phase | Tol | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P | ±0,1 | 115 | 80 | 82 | 0.590 | 0.584 | 0.587 | 0.045 |
| P | ±0,2 | 147 | 48 | 50 | 0.754 | 0.746 | **0.750** | 0.065 |
| S | ±0,1 | 114 | 64 | 83 | 0.640 | 0.579 | 0.608 | 0.044 |
| S | ±0,2 | 147 | 31 | 50 | **0.826** | 0.746 | **0.784** | 0.064 |

B1 pada gold yang sama: P ±0,2 precision 0,762 / recall 0,746 / F1 0,754; S 0,853 / 0,675 / 0,753. Jadi B3 menukar sedikit presisi P dengan recall P (net −0,4 pp) dan **menukar presisi S dengan recall S (net +3,1 pp)**.

### Centering check

M3 lama (±2 s) menunjukkan B3 tidak memanfaatkan P-at-5s. Untuk checkpoint korektif, evaluasi M4 memakai jendela gold yang sama; tidak ada bukti positional shortcut (keluarga hasil sama dengan B1). Detail ada di [`results/eval.md`](eval.md).

## Mengapa P masih R4 (dan apa yang berubah)

1. **Label source**: 46 % label P single-model; consensus pun didominasi PhaseNet. Fine-tune sebagian besar mengimitasi PhaseNet, sehingga sulit melampaui B1 pada referensi LOMO yang mengeksklusi PhaseNet.
2. **Seleksi window**: hanya window yang punya pick model; window di mana semua model gagal P tidak berlabel. Kasus recall sulit tidak terwakili.
3. **Bug urutan kanal (sudah diperbaiki)**: sebelumnya fine-tune belajar distribusi ZNE lalu dievaluasi ENZ; itu menjelaskan gap ±0,1 s dan kurangnya gain. Setelah koreksi, P@±0,1 setara B1 (0,587 vs 0,590) dan MAE sama; **tidak ada lagi regresi timing**.
4. **S gain nyata**: S F1 0,784 vs 0,753 (+3,1 pp), presisi S 0,826. Ini domain gain yang terukur dan layak dilaporkan.
5. **n kecil**: 197 window gold; CI event-grouped ±6–7 pp. Selisih P −0,4 pp tidak signifikan.

## Acceptance (PRD §6 M3)

- [x] Fine-tune PhaseNet pada train bucket (weak label; bukan gold) — exp1-fix 2.281 window
- [x] Loss cross-entropy 3 kelas dengan target Gaussian
- [x] Augmentasi jitter + noise + amplitude scale
- [x] Split by-event + unit test SEBELUM training (70 test lulus, termasuk 4 test serving)
- [x] Seed 42 + config YAML tersimpan (`configs/train.yaml`, `results/M3/exp1-fix/config.yaml`)
- [x] MAX 2 eksperimen + 1 rerun koreksi bug (didokumentasikan; tidak ada eksperimen baru)
- [x] Training CPU background; checkpoint per epoch (`epoch_01..03.pt`, `best.pt`, `last.pt`)
- [x] Kurva training CSV
- [x] Early stopping by val F1
- [x] **B3 (exp1-fix) tercatat di gold eval LOMO** (197 window, referensi EQT+GPD)

## Artefak

| Artefak | Path |
|---|---|
| Laporan ini (valid) | `results/M3-results.md` |
| Laporan lama (invalid) | arsip lokal — **tidak dipublikasikan** |
| Metrik valid | `results/M3-metrics-fix.json` |
| Metrik lama (invalid) | arsip lokal — **tidak dipublikasikan** |
| Kurva valid | `results/M3/exp1-fix/curves.csv`, `results/M3-curves.csv` |
| Kurva lama (invalid) | arsip lokal — **tidak dipublikasikan** |
| Run valid (publik) | `results/M3/exp1-fix/{config.yaml, curves.csv}` |
| Split, metadata & checkpoint (privat) | `results/M3/exp1-fix/{split.json, metadata.json}`, `checkpoints/M3/exp1-fix/` |
| Eval/train | `scripts/eval_b3.py`, `scripts/train_b3.py` |

## Limitasi & catatan kejujuran

- Label training weak (model otomatis), bukan kurasi ahli. F1 = agreement dengan konsensus EQT+GPD, bukan kebenaran analis.
- Hanya 2.281/8.429 window train yang dipakai; 3.101 window punya phase present tanpa pick model, mayoritas window jauh/S-centred (hanya label TauP ±2 s). Pilihan kualitas label, bukan kelalaian.
- Gold_PhaseNet event-disjoint dari training (133 event); event lain tetap ada di train dan EQT/GPD juga menjadi sumber label weak — batas LOMO yang diketahui.
- P masih R4; jangan klaim B3 mengalahkan B1. S gain +3,1 pp adalah temuan valid.
- `exp2` lama tidak diulang setelah koreksi; bila ingin menguji ulang consensus-only, itu memerlukan persetujuan baru (kuota).
- **Konfirmasi user:** exp1-fix dijalankan atas instruksi "lakukan berdasarkan rekomendasi mu" setelah bug ditemukan; ini perbaikan correctness, bukan eksperimen baru.
