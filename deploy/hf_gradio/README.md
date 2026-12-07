---
title: SeisPicker B3
emoji: 🌋
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.12"
pinned: false
---

# SeisPicker B3 — live P/S picker

Automatic P/S phase picking for a 30 s, 3-component, 100 Hz seismic window.
The **code is public**; the **dataset, checkpoints and ONNX weights are private**
and fetched at startup from the private HF model repo `Kaido1/seis-picker-b3`
via the `HF_TOKEN` and `SPICKER_MODEL_REPO` Space secrets.

- **Input:** the synthetic example, or upload a private `.npz` with
  `waveform` shaped `(3, 3001)` in ZNE order (optional `sampling_rate=100`).
- **Model:** PhaseNet fine-tuned on Indonesian weak labels (`exp1-fix`),
  ONNX, 1.1 MB. P F1@±0.2 = 0.750; S F1 = 0.784 on the LOMO gold set.
- **Honesty:** P is tied with zero-shot PhaseNet (R4); S improves +3.1 pp.
  Picks are automatic, not analyst-verified; gold labels are model consensus
  and can share systematic bias (PRD §4.3).
- **Privacy:** no real waveforms, samples, checkpoints or weights are in this
  Space. The synthetic example is generated in-app. The first/last 2.5 s of
  each window are blinded (PhaseNet `classify` rule).

Hardware: **ZeroGPU** (free Gradio path); the ONNX runs on CPU inside the
container. This is the PRD's Gradio fallback (M5).
