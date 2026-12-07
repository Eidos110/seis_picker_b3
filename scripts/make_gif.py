#!/usr/bin/env python
"""M5 hero GIF on a synthetic window (privacy-preserving; no real data)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from spicker.serve.app import synthetic_window  # noqa: E402
from spicker.serve.picks import OnnxPicker  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", default="artifacts/phasenet_b3.onnx")
    parser.add_argument("--out", default="docs/hero.gif")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    onnx = ROOT / args.onnx
    if not onnx.exists():
        raise SystemExit(f"private ONNX not found: {onnx}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    waveform = synthetic_window()
    result = OnnxPicker(onnx, threshold=0.3).pick(waveform)
    time = np.arange(waveform.shape[1]) / 100.0

    fig, axes = plt.subplots(
        4, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1.1]}
    )
    traces = []
    cursors = []
    for index, (axis, name) in enumerate(zip(axes[:3], ("Z", "N", "E"))):
        trace, = axis.plot(time, waveform[index], color="#333333", linewidth=0.7)
        traces.append(trace)
        cursor = axis.axvline(0.0, color="#ff7f0e", linewidth=1.0, alpha=0.8)
        cursors.append(cursor)
        axis.set_ylabel(name)
        axis.grid(alpha=0.25)
        axis.set_xlim(0, time[-1])
    half = np.percentile(np.abs(waveform), 99)
    for axis in axes[:3]:
        axis.set_ylim(-1.15 * half, 1.15 * half)
    axes[0].set_title(
        "SeisPicker B3 — synthetic example (no real data)", fontsize=11
    )
    if result.p_time is not None:
        for axis in axes[:3]:
            axis.axvline(result.p_time, color="#1f77b4", linewidth=1.4, alpha=0.9)
    if result.s_time is not None:
        for axis in axes[:3]:
            axis.axvline(result.s_time, color="#d62728", linewidth=1.4, alpha=0.9)
    axes[2].set_xlabel("")
    axes[3].plot(time, result.probabilities[1], color="#1f77b4", label="P")
    axes[3].plot(time, result.probabilities[2], color="#d62728", label="S")
    axes[3].axhline(0.3, color="black", linestyle="--", linewidth=0.7)
    axes[3].set_ylim(0, 1)
    axes[3].set_ylabel("probability")
    axes[3].set_xlabel("Time (s)")
    axes[3].grid(alpha=0.25)
    axes[3].legend(loc="upper right", fontsize=8)
    axes[0].legend(
        handles=[
            plt.Line2D([], [], color="#1f77b4", label=f"P {result.p_time:.2f} s" if result.p_time else "P —"),
            plt.Line2D([], [], color="#d62728", label=f"S {result.s_time:.2f} s" if result.s_time else "S —"),
        ],
        loc="upper right",
        fontsize=8,
    )
    fig.tight_layout()

    def update(frame: int):
        x = time[min(int((frame + 1) / args.frames * (len(time) - 1)), len(time) - 1)]
        for cursor in cursors:
            cursor.set_xdata([x, x])
        return cursors

    animation = FuncAnimation(fig, update, frames=args.frames, interval=1000 / args.fps, blit=False)
    animation.save(out, writer=PillowWriter(fps=args.fps), dpi=100)
    plt.close(fig)
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({size_mb:.2f} MB, {args.frames} frames)")
    if size_mb > 5.0:
        print("warning: GIF exceeds 5 MB; reduce --frames or --dpi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
