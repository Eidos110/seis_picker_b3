"""B0 baseline: 1–20 Hz STA/LTA (STA 1 s, LTA 10 s) in numpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from obspy import UTCDateTime
from scipy.signal import butter, sosfiltfilt


@dataclass
class StaTrigger:
    p_time: UTCDateTime | None
    s_time: UTCDateTime | None
    p_ratio: float | None
    s_ratio: float | None


def bandpass(data: np.ndarray, fs: float, low: float, high: float, order: int) -> np.ndarray:
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(data, dtype=np.float64))


def causal_average(values: np.ndarray, length: int) -> np.ndarray:
    kernel = np.ones(length, dtype=np.float64) / float(length)
    return np.convolve(values, kernel, mode="full")[: len(values)]


def sta_lta_ratio(
    values: np.ndarray,
    sta_samples: int,
    lta_samples: int,
    fixed_lta: bool = False,
) -> np.ndarray:
    energy = np.asarray(values, dtype=np.float64) ** 2
    sta = causal_average(energy, sta_samples)
    if fixed_lta:
        # LTA from the first 10 s noise; avoids P energy contaminating S.
        lta = np.full_like(energy, float(energy[:lta_samples].mean()))
    else:
        lta = causal_average(energy, lta_samples)
    return sta / (lta + 1e-12)


def _first_trigger(ratio: np.ndarray, start: int, threshold: float) -> int | None:
    if start >= len(ratio):
        return None
    candidates = np.flatnonzero(ratio[start:] > threshold)
    if candidates.size == 0:
        return None
    return int(start + candidates[0])


def pick_b0(
    waveform: np.ndarray,
    start_time: UTCDateTime,
    config: dict,
) -> StaTrigger:
    """Pick P on Z and S on horizontal energy from a 3-component window."""
    params = config["b0_sta_lta"]
    fs = 100.0
    order = int(params["filter_order"])
    low, high = params["bandpass_hz"]
    data = np.asarray(waveform, dtype=np.float64)
    if data.shape[0] != 3 or data.shape[1] < int(params["lta_seconds"] * fs) + 1:
        return StaTrigger(None, None, None, None)

    z = bandpass(data[0], fs, low, high, order)
    horizontal = bandpass(data[1], fs, low, high, order) ** 2 + bandpass(
        data[2], fs, low, high, order
    ) ** 2

    sta_samples = int(round(params["sta_seconds"] * fs))
    lta_samples = int(round(params["lta_seconds"] * fs))
    start_index = lta_samples + int(round(float(params.get("search_start_s", 0.0)) * fs))
    fixed_lta = params.get("lta_mode", "fixed_pre_event") == "fixed_pre_event"

    p_ratio = sta_lta_ratio(
        z, sta_samples, lta_samples, fixed_lta=fixed_lta
    )
    p_index = _first_trigger(p_ratio, start_index, float(params["p_threshold"]))

    s_index = None
    s_ratio = None
    if params.get("detect_s", False):
        horizontal = bandpass(data[1], fs, low, high, order) ** 2 + bandpass(
            data[2], fs, low, high, order
        ) ** 2
        s_ratio = sta_lta_ratio(
            np.sqrt(horizontal), sta_samples, lta_samples, fixed_lta=fixed_lta
        )
        s_start = lta_samples
        if p_index is not None:
            s_start = max(
                s_start,
                p_index
                + int(round(float(params.get("s_search_after_p_s", 2.0)) * fs)),
            )
        s_index = _first_trigger(
            s_ratio, s_start, float(params.get("s_threshold", 3.0))
        )

    correction = float(params.get("pick_latency_s", 0.0))
    p_time = (
        start_time + (p_index + correction * fs) / fs
        if p_index is not None
        else None
    )
    s_time = (
        start_time + (s_index + correction * fs) / fs
        if s_index is not None
        else None
    )

    return StaTrigger(
        p_time=p_time,
        s_time=s_time,
        p_ratio=float(p_ratio[p_index]) if p_index is not None else None,
        s_ratio=float(s_ratio[s_index]) if s_index is not None else None,
    )
