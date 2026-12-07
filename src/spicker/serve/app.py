"""Streamlit demo for the B3 ONNX picker (M5).

Run locally:  streamlit run src/spicker/serve/app.py
HF Space:     the ONNX is downloaded from a private model repo using the
              HF_TOKEN secret (SPICKER_MODEL_REPO must name that repo).
No dataset or checkpoint is bundled; the synthetic example is generated in-app.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
if not (ROOT / "configs" / "serve.yaml").exists():
    # Local layout: src/spicker/serve/app.py -> repo root.
    ROOT = Path(__file__).resolve().parents[3]
for candidate in (ROOT, ROOT / "src"):
    if (candidate / "spicker").is_dir():
        sys.path.insert(0, str(candidate))
CONFIG_PATH = ROOT / "configs" / "serve.yaml"


def secret(key: str, default: str | None = None) -> str | None:
    """Read a secret from env (local/HF) or st.secrets (Streamlit Cloud)."""
    value = os.environ.get(key)
    if value:
        return value
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_onnx() -> Path:
    configured = Path(os.environ.get("SPICKER_ONNX", str(ROOT / load_config()["onnx_path"])))
    if configured.exists():
        return configured
    # HF Space path: fetch the private model with the Space secret.
    repo = secret("SPICKER_MODEL_REPO")
    token = secret("HF_TOKEN")
    if repo and token:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo,
            filename="phasenet_b3.onnx",
            token=token,
            cache_dir=os.environ.get(
                "SPICKER_CACHE_DIR", str(Path(tempfile.gettempdir()) / "seis-picker-model")
            ),
        )
        return Path(path)
    return configured


def synthetic_window(seed: int = 7) -> np.ndarray:
    """A clearly-labelled synthetic ZNE 30 s window (no real data)."""
    rng = np.random.default_rng(seed)
    t = np.arange(3001) / 100.0
    p_time, s_time = 5.0, 15.0

    def ricker(center: float, freq: float = 5.0) -> np.ndarray:
        x = np.pi * freq * (t - center)
        return (1.0 - 2.0 * x**2) * np.exp(-(x**2))

    noise = rng.normal(0.0, 0.08, (3, 3001))
    waveform = noise.copy()
    waveform[0] += 1.0 * ricker(p_time, 5.0) + 1.2 * ricker(s_time, 2.5)
    waveform[1] += 0.9 * ricker(s_time, 2.5)
    waveform[2] += 1.1 * ricker(s_time, 2.5)
    return waveform.astype(np.float32)


def read_upload(uploaded) -> tuple[np.ndarray, float]:
    data = np.load(uploaded, allow_pickle=False)
    if "waveform" in data:
        waveform = np.asarray(data["waveform"])
        sampling_rate = float(data["sampling_rate"]) if "sampling_rate" in data else 100.0
    elif len(data.files) == 1:
        waveform = np.asarray(data[data.files[0]])
        sampling_rate = 100.0
    else:
        raise ValueError("npz must contain 'waveform' (3 x 3001) and optionally 'sampling_rate'")
    if waveform.ndim == 2 and waveform.shape[0] == 3001 and waveform.shape[1] == 3:
        waveform = waveform.T
    return waveform, sampling_rate


def main() -> None:
    st.set_page_config(page_title="SeisPicker B3", page_icon="🌋", layout="wide")
    st.title("SeisPicker — B3 PhaseNet P/S picker")
    st.caption(
        "Automatic picks on a 30 s, 3-component, 100 Hz window. "
        "Not analyst-verified; B3 is tied with zero-shot PhaseNet on P (R4) and "
        "improves S by +3.1 pp on the LOMO gold set."
    )

    config = load_config()
    onnx_path = resolve_onnx()
    if not onnx_path.exists():
        st.error(
            "ONNX model not found. Put the private artifact at "
            f"`{config['onnx_path']}` or set `SPICKER_ONNX`; for the HF Space, "
            "set the `SPICKER_MODEL_REPO` and `HF_TOKEN` secrets."
        )
        st.stop()

    from spicker.serve.picks import OnnxPicker

    @st.cache_resource
    def get_picker(path: str, threshold: float) -> OnnxPicker:
        return OnnxPicker(
            path,
            threshold=threshold,
            edge_blind_samples=int(config.get("edge_blind_samples", 250)),
            sampling_rate=float(config.get("sampling_rate_hz", 100)),
            n_samples=int(config.get("max_window_samples", 3001)),
        )

    with st.sidebar:
        st.header("Input")
        source = st.radio("Window", ["Synthetic example", "Upload .npz"])
        threshold = st.slider("Pick threshold", 0.05, 0.90, float(config.get("pick_threshold", 0.30)), 0.05)
        st.caption(
            "Synthetic example is generated in-app (a Ricker wavelet + noise); "
            "it is **not** a real event and no dataset is bundled."
        )

    if source == "Synthetic example":
        waveform = synthetic_window()
        sampling_rate = 100.0
        st.info("Showing a synthetic example. Upload a real 3×3001 @100 Hz `.npz` to pick your own window.")
    else:
        uploaded = st.file_uploader("Upload .npz (waveform: 3×3001, optional sampling_rate)", type=["npz"])
        if uploaded is None:
            st.stop()
        try:
            waveform, sampling_rate = read_upload(uploaded)
        except Exception as exc:
            st.error(f"Could not read the upload: {exc}")
            st.stop()

    picker = get_picker(str(onnx_path), threshold)
    try:
        result = picker.pick(waveform, sampling_rate)
    except Exception as exc:
        st.error(f"Picking failed: {exc}")
        st.stop()

    import matplotlib.pyplot as plt

    time = np.arange(waveform.shape[1]) / sampling_rate
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for index, (axis, name) in enumerate(zip(axes, ("Z", "N", "E"))):
        axis.plot(time, waveform[index], color="#333333", linewidth=0.7)
        if result.p_time is not None:
            axis.axvline(result.p_time, color="#1f77b4", linewidth=1.3, label="P" if index == 0 else None)
        if result.s_time is not None:
            axis.axvline(result.s_time, color="#d62728", linewidth=1.3, label="S" if index == 0 else None)
        axis.set_ylabel(name)
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Waveform with B3 picks")
    fig.tight_layout()
    st.pyplot(fig)

    if result.p_time is not None or result.s_time is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("P time", f"{result.p_time:.2f} s" if result.p_time is not None else "—")
        col2.metric("P confidence", f"{result.p_confidence:.3f}" if result.p_confidence is not None else "—")
        col3.metric("S time", f"{result.s_time:.2f} s" if result.s_time is not None else "—")
        col4.metric("S confidence", f"{result.s_confidence:.3f}" if result.s_confidence is not None else "—")
    else:
        st.warning("No pick above the threshold in this window.")

    fig2, axis = plt.subplots(figsize=(11, 2.6))
    axis.plot(time, result.probabilities[1], color="#1f77b4", label="P probability")
    axis.plot(time, result.probabilities[2], color="#d62728", label="S probability")
    axis.axhline(threshold, color="black", linestyle="--", linewidth=0.8, label=f"threshold {threshold:.2f}")
    axis.set_ylim(0, 1)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Probability")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right", fontsize=8)
    fig2.tight_layout()
    st.pyplot(fig2)

    st.caption(
        "Known limitations: automatic QC/consensus labels, not analyst truth; "
        "shared model bias is possible (§4.3); picks are relative to the window "
        "start; the first/last 2.5 s are blinded. Dataset, checkpoints and the "
        "ONNX weights are kept private."
    )


if __name__ == "__main__":
    main()
