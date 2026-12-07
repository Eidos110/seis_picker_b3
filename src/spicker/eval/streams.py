"""Shared stream/pick helpers for baseline and B3 evaluation.

Kept separate from the scripts so M2 and M3 use exactly the same window
construction and one-pick-per-phase aggregation.
"""

from __future__ import annotations

import numpy as np
from obspy import Stream, Trace, UTCDateTime


def stored_stream(
    record: dict,
    waveform: np.ndarray,
    scale: float,
    pad: bool = False,
    shift_s: float = 0.0,
) -> Stream:
    """Build a 3-component ZNE stream from a stored int16 window.

    ``pad`` symmetrically zero-pads to 60 s (EQTransformer's native length).
    ``shift_s`` moves the waveform content later (positive) or earlier
    (negative) and zero-fills the vacated edge; the caller must shift reference
    times by the same amount. Used for the B3 centring-sensitivity check.
    """
    data = waveform.astype(np.float64) * scale
    start = UTCDateTime(record["window_start_utc"])
    if pad:
        data = np.pad(data, ((0, 0), (1500, 1500)))
        start = start - 15.0
    shift = int(round(float(shift_s) * 100.0))
    if shift > 0:
        data = np.concatenate(
            [np.zeros((data.shape[0], shift)), data[:, :-shift]], axis=1
        )
    elif shift < 0:
        data = np.concatenate(
            [data[:, -shift:], np.zeros((data.shape[0], -shift))], axis=1
        )
    traces = []
    for row, channel in zip(data, ("BHZ", "BHN", "BHE")):
        trace = Trace(data=row.copy())
        trace.stats.channel = channel
        trace.stats.starttime = start
        trace.stats.sampling_rate = 100.0
        traces.append(trace)
    return Stream(traces=traces)


def best_picks(picks, min_confidence: float) -> dict:
    """One P and one S pick per window (highest confidence; S after P + 1 s)."""
    p_candidates = [
        pick
        for pick in picks
        if pick.phase == "P"
        and pick.peak_time is not None
        and float(pick.peak_value) >= min_confidence
    ]
    p_pick = (
        max(p_candidates, key=lambda pick: float(pick.peak_value))
        if p_candidates
        else None
    )
    after = p_pick.peak_time + 1.0 if p_pick is not None else None
    s_candidates = [
        pick
        for pick in picks
        if pick.phase == "S"
        and pick.peak_time is not None
        and float(pick.peak_value) >= min_confidence
        and (after is None or pick.peak_time > after)
    ]
    s_pick = (
        max(s_candidates, key=lambda pick: float(pick.peak_value))
        if s_candidates
        else None
    )
    return {
        "p": p_pick.peak_time.timestamp if p_pick is not None else None,
        "s": s_pick.peak_time.timestamp if s_pick is not None else None,
        "p_conf": float(p_pick.peak_value) if p_pick is not None else None,
        "s_conf": float(s_pick.peak_value) if s_pick is not None else None,
    }
