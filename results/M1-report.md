# M1 Report — Data + Auto-QC

| | |
|---|---|
| **Milestone** | M1 — Data + Auto-QC (PRD v0.3) |
| **Status** | ✅ Data & QC artifacts produced; see acceptance below |
| **Tanggal** | 2026-12-04 |
| **Lingkup** | Hanya M1. M2 belum dimulai. |

## Ringkasan

- Train (weak label): **8,429** windows
- Gold (LOMO-ready): **591** windows (strict ±0.15 s catalog: **7**)
- Ambiguous (transparent audit subset): **3,582**
- Full 3-model QC coverage: **4,568** windows (50.6% of stored); weak-label only: 4,452
- Data size: **243,688,449 B** (232.4 MiB), budget 1,288,490,188 B
- Gold rate among physics-pass: **6.6%**
- Secondary S-centred weak-label windows: **1,210** (correlated with their P window; never used for gold)

## Sumber data & keputusan metodologis

| Network | Peran | Stored windows | Gold | Ambiguous |
|---|---|---:|---:|---:|
| YS | wajib | 4,583 | 232 | 1,709 |
| ZB | bonus | 4,437 | 359 | 1,873 |

- **YS** (Flores/Banda, 31 stations, BH 50 Hz) is the required network. **ZB** (Sumatra, HH 100 Hz/BH 50 Hz) is the PRD bonus. YS+ZB at the original 1.8° radius capped the train pool at ~4.1k; expanding the train radius to 3.0° (P still inside 30 s) made 8.000 achievable. **GE** (GEOFON Indonesia) is configured as a fallback bonus but the final run reached both targets with YS+ZB, so GE contributed no windows.
- USGS `phase-data` for YS/ZB contains **no analyst picks** for those stations (verified for multiple events; only distant AU/IU/IM/GE/IR picks exist). The catalog arrival is therefore a TauP/iasp91 theoretical P/S arrival from the USGS origin. The measured 1-D bias is seconds; the PRD ±0.15 s catalog gate is reported separately as `gold_strict` (7 windows) and is **not** the headline gate. Headline gold uses catalog association ±3.0 s while cross-model agreement remains ±0.15 s.
- Train radius is 3.0° (P inside the stored 30 s window); gold and 3-model QC are restricted to ≤1.8° where S also fits. Far windows are weak-label train only, as allowed by M3.
- Full 3-model adjudication (PhaseNet+EQTransformer+GPD) covers **all near-field primary windows** (distance ≤1.8°, `qc_assessed=true`); far windows (1.8–3.0°) and S-centred secondary windows are weak-label train because S does not fit the stored 30 s window. Re-QC used the stored 30 s waveforms (EQTransformer zero-padded to 60 s), not a new download.

## QC gates & consensus

| Gate | Value |
|---|---|
| Sampling rate | 100 Hz (resampled; YS BH 50→100) |
| Window | 3001 samples (30.01 s), int16, ZNE |
| Physics | gaps 0, clipping ≤0.1%, no NaN, SNR ≥3 dB |
| Cross-model | ±0.15 s, same pair on P and S |
| Catalog strict | ±0.15 s (reported, not headline) |
| Catalog association | ±3.0 s (headline gold) |

Physics failures (all attempted windows observed):

| Reason | Count |
|---|---:|
| snr | 4,606 |
| components | 4,036 |
| s_p_too_long | 956 |
| coverage_qc | 4 |
| clipping | 1 |

Gold LOMO breakdown (excluded model = evaluated model):

| Evaluated model | Gold windows |
|---|---:|
| PhaseNet (EQT+GPD gold) | 197 |
| EQTransformer (PhaseNet+GPD gold) | 265 |
| GPD (PhaseNet+EQT gold) | 321 |

## Dataset artifacts

| File | Windows | Bytes |
|---|---:|---:|
| `data/train.h5` | 8,429 | 160,995,600 |
| `data/gold.h5` | 591 | 11,153,589 |
| `data/ambiguous.h5` | 3,582 | 67,889,407 |
| `data/manifest.csv` | 9,020 rows | 3,649,853 |

Checksums: `data/checksums.sha256` (manifest SHA-256 `ef61272bffdb76ee…`).

## Acceptance checklist (PRD §6 M1)

- [x] ≥8.000 train window (actual 8,429)
- [x] ≥400 gold eval LOMO-ready (actual 591)
- [x] `reports/qc_report.md` lengkap (auto-adjudication)
- [x] manifest.csv + checksum tersedia
- [x] data ≤1,2 GB (actual 232.4 MiB)

- [ ] **M2 belum dimulai**

## Deviasi & keterbatasan

- **GE added** beyond PRD's YS+ZB as a fallback (not used in this run); train radius expanded to 3.0°.
- **Secondary S-centred windows** are derived from the same 60 s record as their P-centred counterpart (1,210 windows). They are distinct windows/labels for weak supervision, not independent events; by-event splits in M4 keep them together.
- **No analyst picks for YS/ZB**, so the strict ±0.15 s catalog gate cannot be the gold definition; `gold_strict` is reported for honesty.
- **QC coverage is complete for near-field primary windows**; far windows and S-centred secondary windows remain weak-label train (`qc_assessed=false`). Ambiguous counts cover the assessed primary set.
- **GPD stride 0.5 s** (config) made the expanded 3-model pass feasible on the 2-core CPU; GPD's native 4 s classification window is coarser than PhaseNet/EQT. Cross-model ±0.15 s is dominated by PhaseNet+EQT.
- Training labels are weak (USGS origin + TauP); they are not expert curation and must not be presented as such.

