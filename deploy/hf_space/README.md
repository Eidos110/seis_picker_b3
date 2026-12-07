---
title: SeisPicker B3
emoji: 🌋
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# SeisPicker B3 — live P/S picker

Automatic P/S phase picking for a 30 s, 3-component, 100 Hz seismic window.
This is the **M5 demo** of the SeisPicker v0.3 portfolio project.

- **Input:** select the synthetic example or upload a `.npz` with `waveform`
  shaped `(3, 3001)` in ZNE order (optionally `sampling_rate=100`).
- **Model:** PhaseNet fine-tuned on Indonesian weak labels (`exp1-fix`),
  exported to ONNX. P F1@±0.2 s = 0.750 and S F1 = 0.784 on the LOMO gold set.
- **Honesty:** P is tied with zero-shot PhaseNet (R4); S improves +3.1 pp.
  Picks are automatic, not analyst-verified; gold labels are model consensus
  and can share systematic bias (PRD §4.3).
- **Privacy:** the dataset, checkpoints and ONNX weights are **not public**.
  The Space downloads the private model at runtime with a Space secret; only
  inference is exposed. No real event data is bundled; the synthetic example is
  generated in-app.

The first/last 2.5 s of each window are blinded (the 250-sample edge rule from
PhaseNet's `classify`), so picks near the window edge are not reported.
