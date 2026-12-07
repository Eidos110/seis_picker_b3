# SeisPicker — Seismic P/S Phase Picker for Indonesia

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/Kaido1/seis-picker-demo)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/Eidos110/seis_picker_b3/actions/workflows/ci.yml/badge.svg)](https://github.com/Eidos110/seis_picker_b3/actions/workflows/ci.yml)

**CPU-only seismic phase picker for Indonesian earthquakes.** It detects P and S
arrivals in 30 s, 3-component, 100 Hz windows, built end-to-end: FDSN data →
automatic QC → leave-one-model-out evaluation → ONNX → live demo. No manual
labels.

[**Try the live demo**](https://huggingface.co/spaces/Kaido1/seis-picker-demo) ·
[Results](#results-lomo-gold) · [How it works](#how-it-works) ·
[Documentation](#documentation)

<img src="docs/hero.gif" width="680" alt="SeisPicker B3 demo">

*Live demo on a synthetic window. The dataset, checkpoints and model weights are
private; upload your own 3×3001 @100 Hz `.npz` in the Space.*

## Results (LOMO gold)

| Model | Gold set (built without it) | n | P F1@±0.1 | P F1@±0.2 | P MAE | S F1@±0.2 |
|---|---|---:|---:|---:|---:|---:|
| B0 STA/LTA (P-only) | gold_PhaseNet (EQT+GPD) | 197 | 0.122 | 0.244 | 0.104 | — |
| B1 PhaseNet zero-shot | gold_PhaseNet (EQT+GPD) | 197 | **0.590** | **0.754** | **0.065** | 0.753 |
| **B3 PhaseNet fine-tuned** | gold_PhaseNet (EQT+GPD) | 197 | 0.587 | 0.750 | 0.065 | **0.784** |
| B2 EQTransformer zero-shot | gold_EQTransformer (PN+GPD) | 265 | 0.567 | 0.707 | 0.061 | 0.592 |

- **B3 − B1:** P **−0.38 pp** (statistical tie; event-grouped 95% CI ±6–7 pp),
  S **+3.05 pp**. **B3 − B0:** P **+50.6 pp**.
- B2 is scored on a different LOMO gold set (n=265) and is not directly
  comparable to B1/B3. B0 is a P-only STA/LTA baseline.
- The fine-tune **does not beat zero-shot PhaseNet on P**. That is the honest
  result, not hidden; the S gain is real. The P timing gap at ±0.1 s
  disappeared after the correction below.
- **Correction:** the first fine-tuning run trained on stored **ZNE** while SeisBench
  feeds the pretrained model **ENZ**. A serving parity check caught it; the
  table uses the corrected ENZ-trained checkpoint. Details:
  [`results/M3-results.md`](results/M3-results.md).

Full P/R/F1, per-SNR/distance/magnitude tables, event bootstrap, failure
examples and the ambiguous bucket:
[`results/eval.md`](results/eval.md) ·
[`results/M2-results.md`](results/M2-results.md) ·
[`results/M3-results.md`](results/M3-results.md).

## Live demo

**<https://huggingface.co/spaces/Kaido1/seis-picker-demo>** · [direct app](https://kaido1-seis-picker-demo.hf.space)

- Pick the synthetic example or upload a private `.npz` with a `(3, 3001)`
  waveform in ZNE order at 100 Hz.
- The model runs ONNX on CPU. The Space code is public; the ONNX is fetched at
  startup from a **private** model repo via a Space secret.
- Hosted as Gradio + ZeroGPU, the free Hugging Face path. A Streamlit frontend
  and FastAPI `/pick` are included for local use.

## What it does

1. **Data:** downloads public FDSN waveforms for Indonesian events (YS required,
   ZB bonus) and cuts 30 s windows at 100 Hz, int16 ZNE.
2. **Automatic QC:** physics gates → three-model consensus (PhaseNet,
   EQTransformer, GPD) → `gold` (LOMO-ready), `train` (weak labels) and a
   transparent `ambiguous` audit bucket. No manual labelling.
3. **Models:** B0 STA/LTA, B1 PhaseNet zero-shot, B2 EQTransformer zero-shot,
   B3 PhaseNet fine-tuned. Every model is scored on a gold set built without it.
4. **Serving:** private ONNX (1.1 MB) → FastAPI, Streamlit and a public Gradio
   Space. Parity vs PyTorch: max abs 1.1e-5, identical picks.

## How it works

```mermaid
flowchart LR
  A[USGS catalog] --> B[FDSN extractor<br/>YS + ZB]
  B --> C[30 s windows<br/>100 Hz, ZNE]
  C --> D[Physics gates]
  D --> E[3-model consensus<br/>PhaseNet · EQTransformer · GPD]
  E --> F[Gold LOMO<br/>591 windows]
  E --> G[Weak-label train<br/>8,429 windows]
  E --> H[Ambiguous audit<br/>3,582 windows]
  F --> I[B0 · B1 · B2 · B3]
  G --> I
  I --> J[ONNX 1.1 MB]
  J --> K[FastAPI · Streamlit · Gradio]
```

## Data and automatic QC

| Artifact | Value |
|---|---:|
| Train (weak labels) | 8,429 windows |
| Gold (LOMO-ready) | 591 windows — PhaseNet 197, EQTransformer 265, GPD 321 |
| Ambiguous audit subset | 3,582 windows |
| Full 3-model QC coverage | 4,568 / 9,020 stored windows (50.6%) |
| Sources | YS 4,583 + ZB 4,437 windows |
| Window / size | 3,001 samples @100 Hz, int16 ZNE · 232 MiB |

USGS has **no analyst picks** for YS/ZB; catalog arrivals are TauP/iasp91
predictions with multi-second 1-D bias. The strict ±0.15 s catalog gate yields
only **7** gold windows and is reported separately; headline gold uses ±3 s
catalog association while cross-model agreement remains ±0.15 s. Train labels
are weak, not expert-curated. See
[`results/M1-report.md`](results/M1-report.md) and
[`reports/qc_report.md`](reports/qc_report.md).

## Reproduce

### Try the live demo (no install)

Open the [Space](https://huggingface.co/spaces/Kaido1/seis-picker-demo), choose
the synthetic example or upload a `(3, 3001)` @100 Hz `.npz`.

### Local frontend (requires the private ONNX)

```bash
make m5-export   # requires the private B3 checkpoint
make demo        # Streamlit; or: make api (FastAPI /pick)
```

### Full pipeline (requires network and private assets)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Linux/macOS: .venv/bin/python

make doctor        # environment, FDSN, DESY weights
make m1            # FDSN download + auto-QC (long; writes data/)
make m2            # B0/B1/B2 baselines on LOMO gold
make m3            # B3 fine-tune + gold eval
make m4            # full 4-model evaluation + 3 figures
make test          # 70 unit tests
```

A clean clone contains **code, configs, tests, reports and figures only**.
`data/`, `checkpoints/` and the ONNX are private and gitignored; `make m1` and
`make m3` need FDSN access and a local checkpoint. `make all` runs
doctor + benchmark + tests. CI runs the test suite via
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Engineering

- **CPU-only:** PhaseNet is ~268k parameters; ~125 windows/s forward+backward on
  a 2-core i5-5200U. End-to-end fine-tuning: **~37 s/epoch** on 2,281 windows
  (the initial 50 min/epoch estimate was far too conservative for this machine).
- **ONNX:** 1.10 MB, opset 17, preprocessing baked in; parity 1.1e-5; picks
  identical; CPU p95 **60 ms**; local FastAPI `/pick` p95 **33 ms**.
- **Tests:** 70 pass (`pytest`), including anti-leakage by-event splits, LOMO,
  metrics, QC rules, Gaussian targets and serving input validation.
- **Disk:** data 232 MiB, ONNX 1.1 MB, checkpoints ~3.3 MB; project budget
  ≤1.9 GB.

### Public code, private assets

| Public (this repo) | Private |
|---|---|
| `src/`, `scripts/`, `configs/`, `tests/` | FDSN waveforms, `manifest.csv`, split event IDs |
| reports, figures, M3 aggregate curves/config | checkpoints, ONNX weights |
| Gradio/Streamlit/FastAPI code | model repo `Kaido1/seis-picker-b3` |

The public Space contains no weights or waveforms; it downloads the private ONNX
at runtime with a Space secret. Deployment details:
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Limitations

- Gold labels are **model consensus**, not analyst picks. LOMO removes
  self-evaluation but not shared model bias; TauP itself has multi-second bias.
  This is a known limitation, not a claim of expert-equivalent labels.
- n=197 for B3; event-grouped 95% CI is ±6–7 pp. The P difference vs B1 is not
  significant.
- Public Gradio round-trip is **~3.6–3.8 s** (plot serialization + SSE + ZeroGPU
  proxy), while model inference is 60 ms. The 1 s target is met at the
  model/serving layer, not at the interactive UI layer.
- The demo is **synthetic/upload-only**: no real waveforms are bundled or
  published. A real-event GIF would expose private data.
- No association, location or magnitude estimation; P/S picking only.

## Documentation

| Document | Contents |
|---|---|
| [`results/M1-report.md`](results/M1-report.md) | dataset, physics gates, 3-model QC, buckets |
| [`results/M2-results.md`](results/M2-results.md) | B0/B1/B2 baseline tables + figures |
| [`results/M3-results.md`](results/M3-results.md) | B3 fine-tune, corrected ZNE/ENZ protocol, curves |
| [`results/eval.md`](results/eval.md) | final 4-model LOMO eval, stratification, error analysis |
| [`reports/qc_report.md`](reports/qc_report.md) | auto-generated QC report |
| [`docs/WEIGHTS.md`](docs/WEIGHTS.md) | weight provenance, SHA-256, licences |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | local/HF/Streamlit deployment and privacy |
| [`results/M3-metrics-fix.json`](results/M3-metrics-fix.json) · [`M3-curves.csv`](results/M3-curves.csv) · [config](results/M3/exp1-fix/config.yaml) | B3 evaluation + training evidence |
| [`docs/figures/`](docs/figures/) | PR curves, residuals, error by SNR, M2 figures |

## License and acknowledgements

Code is released under the [MIT License](LICENSE). The waveform data and model
weights are **not redistributed**; pretrained PhaseNet/EQTransformer/GPD weights
come from DESY/SeisBench and retain their original licences (see
[`docs/WEIGHTS.md`](docs/WEIGHTS.md)).

Built on [PhaseNet](https://doi.org/10.1093/gji/ggy423) (Zhu & Beroza, 2019),
[SeisBench](https://doi.org/10.1785/0220220116) (Woollam et al., 2022), ObsPy,
and public FDSN data from the YS/ZB networks with the USGS catalog.

## Status

The live demo, code and evaluation reports are complete. A longer write-up and
demo video are in progress.
