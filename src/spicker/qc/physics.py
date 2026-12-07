"""Deterministic physics gates (PRD §4.1, lapis 1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from obspy import Stream

COMPONENT_SUFFIX = {"Z": "Z", "N": "N", "E": "E", "1": "N", "2": "E"}


@dataclass
class PhysicsResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    snr_db: float | None = None
    max_amplitude: float = 0.0
    clipped_fraction: float = 0.0
    nan_fraction: float = 0.0

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reasons": self.reasons,
            "snr_db": self.snr_db,
            "max_amplitude": self.max_amplitude,
            "clipped_fraction": self.clipped_fraction,
            "nan_fraction": self.nan_fraction,
        }


def component_letter(trace) -> str | None:
    return COMPONENT_SUFFIX.get(trace.stats.channel[-1].upper())


def check_window(
    st: Stream, p_index: int, config: dict, window_samples: int | None = None
) -> PhysicsResult:
    """Check a 3-component window.

    ``p_index`` is the sample index of the predicted/consensus P arrival; the
    SNR uses ``noise_window_s`` before it and ``signal_window_s`` after it.
    ``window_samples`` overrides the config value for the 60 s QC window.
    """
    gates = config["physics_gates"]
    reasons: list[str] = []
    result = PhysicsResult(ok=False)

    if len(st) != 3:
        reasons.append("components")
        result.reasons = reasons
        return result
    if {component_letter(trace) for trace in st} != {"Z", "N", "E"}:
        reasons.append("components")

    expected_rate = float(gates["sampling_rate_hz"])
    tolerance = float(gates["sampling_rate_tolerance_hz"])
    expected_samples = (
        int(window_samples)
        if window_samples is not None
        else int(gates["window_samples"])
    )
    for trace in st:
        if abs(float(trace.stats.sampling_rate) - expected_rate) > tolerance:
            reasons.append("sampling_rate")
            break
    for trace in st:
        if int(trace.stats.npts) != expected_samples:
            reasons.append("length")
            break

    nan_fraction = 0.0
    clipped_fraction = 0.0
    max_amplitude = 0.0
    for trace in st:
        data = np.asarray(trace.data, dtype=np.float64)
        if data.size == 0:
            reasons.append("empty")
            continue
        finite = np.isfinite(data)
        trace_nan = 1.0 - float(finite.mean())
        nan_fraction = max(nan_fraction, trace_nan)
        if trace_nan > float(gates["max_nan_fraction"]):
            reasons.append("nan")
        if not np.any(finite):
            continue
        amplitude = float(np.max(np.abs(data[finite])))
        max_amplitude = max(max_amplitude, amplitude)
        if amplitude > 0:
            clipped = float(
                np.mean(np.abs(data[finite]) >= amplitude * (1.0 - 1e-9))
            )
            clipped_fraction = max(clipped_fraction, clipped)

    if max_amplitude < float(gates["min_amplitude_counts"]):
        reasons.append("amplitude")
    if clipped_fraction > float(gates["max_clipped_fraction"]):
        reasons.append("clipping")

    z_trace = next(
        (trace for trace in st if component_letter(trace) == gates["snr_component"]),
        None,
    )
    snr_db = None
    if z_trace is None:
        reasons.append("missing_snr_component")
    else:
        rate = float(z_trace.stats.sampling_rate)
        noise_samples = int(round(float(gates["noise_window_s"]) * rate))
        signal_samples = int(round(float(gates["signal_window_s"]) * rate))
        data = np.asarray(z_trace.data, dtype=np.float64)
        start = int(p_index) - noise_samples
        stop = int(p_index) + signal_samples
        if start < 0 or stop > data.size or noise_samples <= 0 or signal_samples <= 0:
            reasons.append("snr_window")
        else:
            noise = data[start : int(p_index)]
            signal = data[int(p_index) : stop]
            noise_rms = float(np.sqrt(np.mean(noise**2)))
            signal_rms = float(np.sqrt(np.mean(signal**2)))
            if noise_rms <= 0 or signal_rms <= 0:
                reasons.append("snr_zero")
            else:
                snr_db = 20.0 * np.log10(signal_rms / noise_rms)
                if snr_db < float(gates["min_snr_db"]):
                    reasons.append("snr")

    # Preserve order while removing duplicates.
    reasons = list(dict.fromkeys(reasons))
    result.ok = not reasons
    result.reasons = reasons
    result.snr_db = round(float(snr_db), 3) if snr_db is not None else None
    result.max_amplitude = max_amplitude
    result.clipped_fraction = clipped_fraction
    result.nan_fraction = nan_fraction
    return result
