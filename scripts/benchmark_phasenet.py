#!/usr/bin/env python
"""Benchmark the original PhaseNet on this CPU (``make benchmark``).

Measures:
  * inference (``torch.inference_mode``) at batch sizes 1 / 8 / 16
  * one full training step (forward + backward + Adam update)
  * p95 latency for a single 30 s window
  * projected minutes/epoch for the M1 target of 8,000 windows

Writes ``results/M0-benchmark.json``. Pure compute benchmark: data loading is
excluded, so real epochs will be somewhat slower (I/O + augmentation).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["SEISBENCH_CACHE_ROOT"] = str(ROOT / "cache" / "seisbench")
RESULTS = ROOT / "results"
WINDOWS_PER_EPOCH = 8_000
PRD_ESTIMATE_MINUTES = 50.0
WINDOW_SAMPLES = 3_001


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(times: list[float], batch_size: int) -> dict:
    mean_batch = sum(times) / len(times)
    return {
        "batch_size": batch_size,
        "iterations": len(times),
        "seconds_total": round(sum(times), 3),
        "seconds_per_batch_mean": round(mean_batch, 4),
        "seconds_per_batch_p95": round(percentile(times, 0.95), 4),
        "windows_per_second": round(batch_size / mean_batch, 3),
        "ms_per_window": round(1000 * mean_batch / batch_size, 2),
    }


def parse_sizes(value: str) -> list[int]:
    sizes = [int(part) for part in value.split(",") if part.strip()]
    if not sizes or any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers")
    return sizes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-batches", default="1,8,16")
    parser.add_argument("--train-batches", default="8,16")
    parser.add_argument("--inference-iters", type=int, default=10)
    parser.add_argument("--train-iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--threads", type=int, default=0, help="0 = PyTorch default"
    )
    parser.add_argument("--out", default=str(RESULTS / "M0-benchmark.json"))
    args = parser.parse_args()

    import numpy as np
    import torch
    from seisbench.models import PhaseNet

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)

    inference_batches = parse_sizes(args.inference_batches)
    train_batches = parse_sizes(args.train_batches)

    print("=" * 72)
    print(" SeisPicker v0.3 — PhaseNet CPU benchmark (M0)")
    print(f" CPU: {platform.processor() or platform.machine()} · "
          f"threads={torch.get_num_threads()} · torch={torch.__version__}")
    print("=" * 72)

    load_started = time.perf_counter()
    model = PhaseNet.from_pretrained("original")
    load_seconds = time.perf_counter() - load_started
    parameters = sum(p.numel() for p in model.parameters())
    print(
        f"\nLoaded PhaseNet original (weights v{getattr(model, 'weights_version', '?')}) "
        f"in {load_seconds:.1f}s · {parameters:,} parameters"
    )

    # Validate the expected input/output contract once.
    sample = torch.randn(1, 3, WINDOW_SAMPLES)
    model.eval()
    with torch.inference_mode():
        sample_out = model(sample)
    if not isinstance(sample_out, (list, tuple)):
        sample_out = [sample_out]
    output_shapes = [tuple(tensor.shape) for tensor in sample_out]
    print(f"Input (3, {WINDOW_SAMPLES}) -> outputs {output_shapes}")

    inference: dict[str, dict] = {}
    print("\nInference (eval mode, torch.inference_mode)")
    for batch_size in inference_batches:
        inputs = torch.randn(batch_size, 3, WINDOW_SAMPLES)
        with torch.inference_mode():
            for _ in range(args.warmup):
                model(inputs)
            times: list[float] = []
            for _ in range(args.inference_iters):
                started = time.perf_counter()
                model(inputs)
                times.append(time.perf_counter() - started)
        result = summarize(times, batch_size)
        inference[f"batch_{batch_size}"] = result
        print(
            f"  batch {batch_size:>2}: {result['windows_per_second']:7.2f} win/s · "
            f"{result['ms_per_window']:7.1f} ms/window · "
            f"p95 {result['seconds_per_batch_p95'] * 1000:7.1f} ms/batch"
        )

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    train_step: dict[str, dict] = {}
    print("\nTraining step (forward + backward + Adam)")
    for batch_size in train_batches:
        inputs = torch.randn(batch_size, 3, WINDOW_SAMPLES)

        def step() -> None:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            if not isinstance(outputs, (list, tuple)):
                outputs = [outputs]
            loss = sum(output.float().pow(2).mean() for output in outputs)
            loss.backward()
            optimizer.step()

        for _ in range(args.warmup):
            step()
        times = []
        for _ in range(args.train_iters):
            started = time.perf_counter()
            step()
            times.append(time.perf_counter() - started)
        result = summarize(times, batch_size)
        train_step[f"batch_{batch_size}"] = result
        print(
            f"  batch {batch_size:>2}: {result['windows_per_second']:7.2f} win/s · "
            f"{result['seconds_per_batch_mean']:6.3f} s/step · "
            f"{WINDOWS_PER_EPOCH / result['windows_per_second'] / 60:5.1f} min/epoch"
        )

    # Single-window latency distribution for the serving target (M5, p95 <= 1 s).
    model.eval()
    latency_input = torch.randn(1, 3, WINDOW_SAMPLES)
    latencies: list[float] = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(latency_input)
        for _ in range(30):
            started = time.perf_counter()
            model(latency_input)
            latencies.append(time.perf_counter() - started)
    single_window = {
        "runs": len(latencies),
        "mean_ms": round(1000 * sum(latencies) / len(latencies), 2),
        "p50_ms": round(1000 * percentile(latencies, 0.50), 2),
        "p95_ms": round(1000 * percentile(latencies, 0.95), 2),
        "max_ms": round(1000 * max(latencies), 2),
    }
    print(
        f"\nSingle-window latency: mean {single_window['mean_ms']:.0f} ms · "
        f"p95 {single_window['p95_ms']:.0f} ms (target <= 1000 ms)"
    )

    best_key = max(
        train_step, key=lambda key: train_step[key]["windows_per_second"]
    )
    best = train_step[best_key]
    epoch_seconds = WINDOWS_PER_EPOCH / best["windows_per_second"]
    epoch_estimates = {
        key: {
            "windows": WINDOWS_PER_EPOCH,
            "minutes_per_epoch": round(
                WINDOWS_PER_EPOCH / value["windows_per_second"] / 60, 2
            ),
        }
        for key, value in train_step.items()
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "PhaseNet original",
        "weights_version": getattr(model, "weights_version", None),
        "parameters": parameters,
        "load_seconds": round(load_seconds, 3),
        "device": "cpu",
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "input_shape": [3, WINDOW_SAMPLES],
        "sampling_rate_hz": 100,
        "output_shapes": output_shapes,
        "inference": inference,
        "train_step": train_step,
        "single_window_latency": single_window,
        "epoch_estimate": {
            "windows_per_epoch": WINDOWS_PER_EPOCH,
            "by_batch_size": epoch_estimates,
            "best_batch_size": int(best_key.split("_")[1]),
            "minutes_per_epoch": round(epoch_seconds / 60, 2),
            "prd_estimate_minutes": PRD_ESTIMATE_MINUTES,
            "ratio_vs_prd": round(
                epoch_seconds / 60 / PRD_ESTIMATE_MINUTES, 3
            ),
        },
        "notes": (
            "Pure compute benchmark (no data loading/augmentation). "
            "Batch size for the epoch estimate: "
            f"{best_key.split('_')[1]}. "
            "PRD assumption: 2.7 windows/s ~= 50 min/epoch for 8,000 windows."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("\n" + "=" * 72)
    print(
        f" EPOCH ESTIMATE (8,000 windows, batch {best_key.split('_')[1]}): "
        f"{epoch_seconds / 60:.1f} min/epoch"
    )
    print(
        f" PRD assumption was {PRD_ESTIMATE_MINUTES:.0f} min/epoch "
        f"(ratio {epoch_seconds / 60 / PRD_ESTIMATE_MINUTES:.2f}x)"
    )
    print(f" Report: {out.relative_to(ROOT)}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
