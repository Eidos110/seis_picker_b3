"""ONNX PhaseNet picker for serving.

Input contract (PRD §6 M5): ``waveform`` is a float32 ``(3, 3001)`` array in
stored **ZNE** order at 100 Hz. The exported ONNX wrapper reorders to ENZ,
normalises per channel and applies softmax; no extra preprocessing is needed
here. Edge blinding (250 samples) matches PhaseNet.classify, so serving picks
reproduce the M4 gold evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PickResult:
    p_time: float | None  # seconds from the window start
    s_time: float | None
    p_confidence: float | None
    s_confidence: float | None
    probabilities: np.ndarray  # (3, n_samples) N/P/S


def validate_waveform(waveform: np.ndarray, n_samples: int = 3001, sampling_rate: float = 100.0) -> np.ndarray:
    array = np.asarray(waveform)
    if array.ndim != 2 or array.shape[0] != 3:
        raise ValueError(f"waveform must have shape (3, n_samples); got {array.shape}")
    if array.shape[1] != n_samples:
        raise ValueError(f"waveform must have {n_samples} samples; got {array.shape[1]}")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("waveform must be numeric")
    if not np.all(np.isfinite(array)):
        raise ValueError("waveform contains NaN or Inf")
    if float(np.max(np.abs(array))) <= 0.0:
        raise ValueError("waveform is all zero")
    if abs(float(sampling_rate) - 100.0) > 1e-6:
        raise ValueError("sampling_rate must be 100 Hz; resample before serving")
    return array.astype(np.float32, copy=False)


class OnnxPicker:
    def __init__(
        self,
        onnx_path,
        *,
        threshold: float = 0.30,
        edge_blind_samples: int = 250,
        sampling_rate: float = 100.0,
        n_samples: int = 3001,
    ):
        self.onnx_path = str(onnx_path)
        self.threshold = float(threshold)
        self.edge_blind_samples = int(edge_blind_samples)
        self.sampling_rate = float(sampling_rate)
        self.n_samples = int(n_samples)
        import onnxruntime as ort  # lazy: unit tests/CI need not install it

        self.session = ort.InferenceSession(
            self.onnx_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def probabilities(self, waveform: np.ndarray, sampling_rate: float = 100.0) -> np.ndarray:
        array = validate_waveform(waveform, self.n_samples, sampling_rate)
        batch = array[None, :, :]
        output = self.session.run([self.output_name], {self.input_name: batch})[0]
        return output[0]

    def pick(self, waveform: np.ndarray, sampling_rate: float = 100.0) -> PickResult:
        probabilities = self.probabilities(waveform, sampling_rate)
        selection = probabilities.copy()
        if self.edge_blind_samples > 0:
            blind = self.edge_blind_samples
            selection[:, :blind] = 0.0
            selection[:, -blind:] = 0.0

        p_index = int(np.argmax(selection[1]))
        p_confidence = float(selection[1][p_index])
        p_time = p_index / self.sampling_rate if p_confidence >= self.threshold else None
        if p_time is None:
            p_confidence = None

        start = 0
        if p_time is not None:
            start = min(
                int(round(p_index + 1.0 * self.sampling_rate)),
                self.n_samples - 1,
            )
        s_slice = selection[2][start:]
        s_index = start + int(np.argmax(s_slice))
        s_confidence = float(selection[2][s_index])
        s_time = s_index / self.sampling_rate if s_confidence >= self.threshold else None
        if s_time is None:
            s_confidence = None

        return PickResult(
            p_time=p_time,
            s_time=s_time,
            p_confidence=p_confidence,
            s_confidence=s_confidence,
            probabilities=probabilities,
        )
