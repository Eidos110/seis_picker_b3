---
library_name: onnx
tags:
  - seismology
  - phase-picking
  - phasenet
  - indonesia
---

# SeisPicker B3 — private ONNX model

PhaseNet (`original` weights) fine-tuned on Indonesian weak labels, exported to
ONNX with preprocessing baked in.

- **Input:** `waveform` float32 `(batch, 3, 3001)` in stored **ZNE** order at
  100 Hz. The wrapper reorders to ENZ, demeans/stds per channel and applies
  softmax.
- **Output:** `probabilities` float32 `(batch, 3, 3001)` for N/P/S.
- **Checkpoint:** `exp1-fix` (corrected ZNE→ENZ training), epoch 1.
- **Gold LOMO:** P F1@±0.2 = 0.750; S F1@±0.2 = 0.784 (197 windows,
  EQTransformer+GPD reference).
- **Size:** ~1.1 MB, opset 17.
- **Parity:** PyTorch vs ONNX max abs prob diff 1.1e-5; picks identical.

**Private / do not redistribute.** The training dataset, checkpoints and this
artifact are kept private; the public Space accesses it through a Space secret.
Picks are automatic, not analyst-verified; the gold labels are model consensus
and may share systematic bias (PRD §4.3).
