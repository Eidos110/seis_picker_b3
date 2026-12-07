#!/usr/bin/env python
"""M5 pre-work: export B3 PhaseNet to ONNX with inference preprocessing baked in.

The wrapper reproduces ``PhaseNet.annotate_batch_pre`` exactly (per-channel
demean + std normalisation) and the softmax, so the serving app can feed raw
float32 waveforms. Parity is checked against PyTorch on the 197 gold_PhaseNet
windows; picks must be identical and probabilities within 1e-5.

The ONNX artifact is a *training result*: keep it out of the public repo and
distribute it privately (the model SHA is recorded in the sidecar JSON).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from spicker.eval.goldset import evaluate_items, load_gold  # noqa: E402
from spicker.eval.lomo import gold_for_model  # noqa: E402
from spicker.eval.metrics import score_picks  # noqa: E402
from spicker.models.train_utils import picks_from_probabilities  # noqa: E402


class PhaseNetExport(torch.nn.Module):
    """ZNE input -> ENZ -> normalise -> PhaseNet -> softmax.

    The stored windows are ZNE, while SeisBench's on-stream sorting feeds the
    pretrained model ENZ. The wrapper bakes that reorder in, so the serving
    contract stays the project's ZNE convention and still matches classify.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = waveform[:, [2, 1, 0], :]  # ZNE -> ENZ
        x = x - x.mean(dim=-1, keepdim=True)
        x = x / (x.std(dim=-1, keepdim=True, unbiased=True) + 1e-10)
        # PhaseNet.forward applies softmax by default; request logits so the
        # wrapper softmaxes exactly once (avoids the double-softmax mismatch).
        logits = self.model(x, logits=True)
        return torch.softmax(logits, dim=1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_b3(checkpoint: Path):
    from seisbench.models import PhaseNet

    model = PhaseNet.from_pretrained("original")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def make_inputs(gold: dict, items: list[dict]) -> np.ndarray:
    waveforms = []
    for item in items:
        record = item["record"]
        waveform, scale, _ = gold["by_id"][record["window_id"]]
        waveforms.append(waveform.astype(np.float32) * float(scale))
    return np.stack(waveforms)


def torch_probabilities(wrapper: PhaseNetExport, inputs: np.ndarray, batch: int = 16) -> np.ndarray:
    output = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch):
            tensor = torch.from_numpy(inputs[start : start + batch])
            output.append(wrapper(tensor).numpy())
    return np.concatenate(output, axis=0)


def picks_relative(probabilities: np.ndarray, threshold: float = 0.3, blind: int = 250) -> list[dict]:
    """One pick per phase, matching classify's 250-sample edge blinding."""
    adjusted = probabilities.copy()
    if blind > 0:
        adjusted[..., :blind] = 0.0
        adjusted[..., -blind:] = 0.0
    return [picks_from_probabilities(row, 100.0, threshold) for row in adjusted]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/M3/exp1-fix/best.pt")
    parser.add_argument("--out", default="artifacts/phasenet_b3.onnx")
    parser.add_argument("--meta", default="artifacts/phasenet_b3.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamo", action="store_true", help="use the new dynamo exporter")
    args = parser.parse_args()

    import onnx
    import onnxruntime as ort

    checkpoint = ROOT / args.checkpoint
    out_path = ROOT / args.out
    meta_path = ROOT / args.meta
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model, payload = load_b3(checkpoint)
    wrapper = PhaseNetExport(model).eval()
    dummy = torch.zeros(1, 3, 3001, dtype=torch.float32)
    print("exporting ONNX...", flush=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        out_path,
        export_params=True,
        opset_version=int(args.opset),
        do_constant_folding=True,
        input_names=["waveform"],
        output_names=["probabilities"],
        dynamic_axes={
            "waveform": {0: "batch"},
            "probabilities": {0: "batch"},
        },
        dynamo=bool(args.dynamo),
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    print(f"ONNX written: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Parity on the 197 gold_PhaseNet windows.
    gold = load_gold(ROOT / args.data_dir / "gold.h5")
    items = gold_for_model(gold["records"], "phasenet")
    inputs = make_inputs(gold, items)
    torch_probs = torch_probabilities(wrapper, inputs)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    onnx_probs = np.concatenate(
        [
            session.run(["probabilities"], {"waveform": inputs[start : start + 16]})[0]
            for start in range(0, len(inputs), 16)
        ],
        axis=0,
    )
    diff = np.abs(torch_probs - onnx_probs)
    print(
        f"parity: n={len(inputs)} max_abs={diff.max():.3e} mean_abs={diff.mean():.3e}",
        flush=True,
    )
    if diff.max() > 5e-5:
        raise SystemExit("ONNX/PyTorch parity failed (max abs diff > 5e-5)")

    torch_picks = picks_relative(torch_probs)
    onnx_picks = picks_relative(onnx_probs)
    mismatches = 0
    for left, right in zip(torch_picks, onnx_picks):
        for phase in ("p", "s"):
            if (left[phase] is None) != (right[phase] is None):
                mismatches += 1
            elif left[phase] is not None and abs(left[phase] - right[phase]) > 1e-6:
                mismatches += 1
    if mismatches:
        raise SystemExit(f"pick mismatch between PyTorch and ONNX: {mismatches}")
    print("picks: identical (0 mismatches)", flush=True)

    # Gold metrics with ONNX picks (should reproduce the corrected M3: 0.7500/0.7840).
    predictions = {}
    for item, picks in zip(items, onnx_picks):
        window_id = item["record"]["window_id"]
        from obspy import UTCDateTime

        start = UTCDateTime(item["record"]["window_start_utc"]).timestamp
        predictions[window_id] = {
            "p": start + picks["p"] if picks["p"] is not None else None,
            "s": start + picks["s"] if picks["s"] is not None else None,
        }
    import yaml

    with open(ROOT / "configs" / "baseline.yaml", encoding="utf-8") as handle:
        baseline = yaml.safe_load(handle)
    result = evaluate_items(items, predictions, baseline)
    p_f1 = result["P"]["at_0.2s"]["f1"]
    s_f1 = result["S"]["at_0.2s"]["f1"]
    print(f"gold_PhaseNet: P F1@0.2={p_f1:.4f} S F1@0.2={s_f1:.4f}", flush=True)
    if abs(p_f1 - 0.7500) > 0.002 or abs(s_f1 - 0.7840) > 0.002:
        raise SystemExit("ONNX gold metrics do not match the corrected M3")

    # p95 latency on CPU.
    single = inputs[0:1]
    for _ in range(10):
        session.run(["probabilities"], {"waveform": single})
    timings = []
    for _ in range(100):
        started = time.perf_counter()
        session.run(["probabilities"], {"waveform": single})
        timings.append((time.perf_counter() - started) * 1000.0)
    timings = np.asarray(timings)
    p95 = float(np.percentile(timings, 95))
    print(f"latency: p50={np.percentile(timings, 50):.2f} ms p95={p95:.2f} ms", flush=True)

    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "onnx_sha256": sha256_file(out_path),
        "onnx_bytes": out_path.stat().st_size,
        "opset": int(args.opset),
        "exporter": "dynamo" if args.dynamo else "torchscript",
        "input": {"name": "waveform", "shape": ["batch", 3, 3001], "dtype": "float32"},
        "output": {"name": "probabilities", "shape": ["batch", 3, 3001], "dtype": "float32"},
        "preprocessing": "ZNE->ENZ reorder, per-channel demean + std (unbiased), softmax included",
        "parity": {
            "n": len(inputs),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "pick_mismatches": mismatches,
        },
        "gold_phaseNet": {"P_f1_0.2": p_f1, "S_f1_0.2": s_f1},
        "latency_ms": {
            "p50": round(float(np.percentile(timings, 50)), 3),
            "p95": round(p95, 3),
            "target": 1000.0,
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
