"""Gradio frontend for the B3 ONNX picker (HF Space, ZeroGPU, private assets).

Public code only: the ONNX is downloaded from the private model repo at
startup using the ``HF_TOKEN`` Space secret. No data, checkpoints or weights
are committed here. The picker code lives in ``picks.py`` (copied from
``src/spicker/serve/picks.py``).
"""

from __future__ import annotations

import spaces  # noqa: E402  must precede CUDA-capable imports (ZeroGPU patch)
import os
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from picks import OnnxPicker


@spaces.GPU(duration=1)
def _zero_present() -> bool:
    """Satisfy the ZeroGPU startup check (never invoked; inference is CPU)."""
    return True

MODEL_REPO = os.environ.get("SPICKER_MODEL_REPO", "Kaido1/seis-picker-b3")
HF_TOKEN_ENV = os.environ.get("HF_TOKEN")
MODEL_PATH = None
MODEL_ERROR = None
PICKER = None
try:
    from huggingface_hub import hf_hub_download

    MODEL_PATH = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="phasenet_b3.onnx",
        token=HF_TOKEN_ENV,
        cache_dir=os.environ.get(
            "SPICKER_CACHE_DIR", str(Path(tempfile.gettempdir()) / "seis-picker-model")
        ),
    )
    PICKER = OnnxPicker(MODEL_PATH, threshold=0.30)
except Exception as exc:  # do not leak tokens/paths in the UI
    MODEL_ERROR = f"{type(exc).__name__}: model download failed"


def synthetic_window(seed: int = 7) -> np.ndarray:
    """Clearly-labelled synthetic ZNE 30 s window (no real data)."""
    rng = np.random.default_rng(seed)
    time = np.arange(3001) / 100.0
    p_time, s_time = 5.0, 15.0

    def ricker(center: float, freq: float) -> np.ndarray:
        x = np.pi * freq * (time - center)
        return (1.0 - 2.0 * x**2) * np.exp(-(x**2))

    waveform = rng.normal(0.0, 0.08, (3, 3001))
    waveform[0] += 1.0 * ricker(p_time, 5.0) + 1.2 * ricker(s_time, 2.5)
    waveform[1] += 0.9 * ricker(s_time, 2.5)
    waveform[2] += 1.1 * ricker(s_time, 2.5)
    return waveform.astype(np.float32)


def read_npz(path: str) -> tuple[np.ndarray, float]:
    data = np.load(path, allow_pickle=False)
    if "waveform" in data:
        waveform = np.asarray(data["waveform"])
        sampling_rate = float(data["sampling_rate"]) if "sampling_rate" in data else 100.0
    elif len(data.files) == 1:
        waveform = np.asarray(data[data.files[0]])
        sampling_rate = 100.0
    else:
        raise ValueError("npz must contain 'waveform' (3 x 3001)")
    if waveform.ndim == 2 and waveform.shape[0] == 3001 and waveform.shape[1] == 3:
        waveform = waveform.T
    if waveform.shape != (3, 3001):
        raise ValueError(f"waveform must be (3, 3001); got {waveform.shape}")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("waveform contains NaN/Inf")
    if abs(sampling_rate - 100.0) > 1e-6:
        raise ValueError("sampling_rate must be 100 Hz")
    return waveform.astype(np.float32), sampling_rate


def make_figure(waveform: np.ndarray, result) -> plt.Figure:
    time = np.arange(waveform.shape[1]) / 100.0
    fig, axes = plt.subplots(
        4, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1.1]}
    )
    for index, (axis, name) in enumerate(zip(axes[:3], ("Z", "N", "E"))):
        axis.plot(time, waveform[index], color="#333333", linewidth=0.7)
        if result.p_time is not None:
            axis.axvline(result.p_time, color="#1f77b4", linewidth=1.3, label="P" if index == 0 else None)
        if result.s_time is not None:
            axis.axvline(result.s_time, color="#d62728", linewidth=1.3, label="S" if index == 0 else None)
        axis.set_ylabel(name)
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("SeisPicker B3 — automatic P/S picks (synthetic/upload; no real data bundled)")
    axes[3].plot(time, result.probabilities[1], color="#1f77b4", label="P probability")
    axes[3].plot(time, result.probabilities[2], color="#d62728", label="S probability")
    axes[3].axhline(0.30, color="black", linestyle="--", linewidth=0.7, label="threshold 0.30")
    axes[3].set_ylim(0, 1)
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("Probability")
    axes[3].grid(alpha=0.25)
    axes[3].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def run(source: str, file_path: str | None, threshold: float):
    if MODEL_ERROR or PICKER is None:
        return None, f"Model unavailable: {MODEL_ERROR}. Check the Space secrets `HF_TOKEN` and `SPICKER_MODEL_REPO`."
    try:
        if source == "Synthetic example":
            waveform = synthetic_window()
            sampling_rate = 100.0
        else:
            if not file_path:
                return None, "Please upload a `.npz` with `waveform` shaped (3, 3001)."
            waveform, sampling_rate = read_npz(file_path)
        PICKER.threshold = float(threshold)
        result = PICKER.pick(waveform, sampling_rate)
    except Exception as exc:
        return None, f"Picking failed: {exc}"

    figure = make_figure(waveform, result)
    p_text = f"{result.p_time:.2f} s ({result.p_confidence:.3f})" if result.p_time is not None else "—"
    s_text = f"{result.s_time:.2f} s ({result.s_confidence:.3f})" if result.s_time is not None else "—"
    summary = (
        f"**P:** {p_text} · **S:** {s_text} · threshold {float(threshold):.2f}\n\n"
        "Automatic picks, not analyst-verified. P is tied with zero-shot PhaseNet "
        "(R4); S improves +3.1 pp on LOMO gold. Gold labels are model consensus "
        "and can share systematic bias (§4.3). The first/last 2.5 s are blinded."
    )
    return figure, summary


demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Radio(["Synthetic example", "Upload .npz"], value="Synthetic example", label="Window"),
        gr.File(file_types=[".npz"], label="Upload (waveform 3×3001 @100 Hz, optional sampling_rate)"),
        gr.Slider(0.05, 0.90, value=0.30, step=0.05, label="Pick threshold"),
    ],
    outputs=[gr.Plot(label="Waveform + picks"), gr.Markdown(label="Result")],
    title="SeisPicker B3 — live P/S picker",
    description=(
        "PhaseNet fine-tuned on Indonesian weak labels, exported to ONNX. "
        "The model is private and downloaded at startup; the dataset/checkpoints "
        "are not in this Space. Synthetic example only — no real event data is bundled."
    ),
)

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
