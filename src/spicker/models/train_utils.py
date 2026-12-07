"""Pure helpers for the B3 training/validation loop.

Kept free of seisbench imports so they can be unit-tested without loading a
model: probability-to-pick decoding (the same one-pick-per-phase convention as
the M2 baselines), validation scoring, and early stopping.
"""

from __future__ import annotations

import math

import numpy as np

from spicker.eval.metrics import score_phase_set
from spicker.models.labels import build_target


def picks_from_probabilities(
    probabilities: np.ndarray,
    sampling_rate: float = 100.0,
    threshold: float = 0.3,
    s_min_separation_s: float = 1.0,
) -> dict:
    """One P and one S pick per window from class probabilities.

    Mirrors the M2 ``best_picks`` convention: the highest-confidence P above
    threshold, then the highest-confidence S at least 1 s after it. Times are
    seconds from the window start; missing phases are ``None``.
    """
    probs = np.asarray(probabilities)
    if probs.ndim != 2 or probs.shape[0] != 3:
        raise ValueError("probabilities must have shape (3, n_samples)")
    n_samples = probs.shape[1]
    rate = float(sampling_rate)

    p_index = int(np.argmax(probs[1]))
    p_time = p_index / rate if probs[1][p_index] >= threshold else None
    p_confidence = float(probs[1][p_index]) if p_time is not None else None

    start = 0
    if p_time is not None:
        start = min(int(round(p_time * rate + s_min_separation_s * rate)), n_samples - 1)
    s_slice = probs[2][start:]
    s_index = start + int(np.argmax(s_slice))
    s_time = s_index / rate if probs[2][s_index] >= threshold else None
    s_confidence = float(probs[2][s_index]) if s_time is not None else None

    return {
        "p": p_time,
        "s": s_time,
        "p_conf": p_confidence,
        "s_conf": s_confidence,
    }


def batch_targets(
    p_times: list[float | None],
    s_times: list[float | None],
    sigma_p: list[float],
    sigma_s: list[float],
    n_samples: int,
    sampling_rate: float,
) -> np.ndarray:
    """Stack per-window soft targets into ``(batch, 3, n_samples)``."""
    targets = [
        build_target(
            n_samples,
            p_time,
            s_time,
            sampling_rate=sampling_rate,
            sigma_p_s=float(sigma_p_value),
            sigma_s_s=float(sigma_s_value),
        )
        for p_time, s_time, sigma_p_value, sigma_s_value in zip(
            p_times, s_times, sigma_p, sigma_s
        )
    ]
    return np.stack(targets, axis=0)


def shift_and_filter_times(
    times: list[float | None],
    shifts_samples: np.ndarray,
    sampling_rate: float,
    duration_s: float,
) -> list[float | None]:
    """Move label times with the jittered waveform; drop out-of-window labels."""
    shifted: list[float | None] = []
    for time_s, shift in zip(times, shifts_samples):
        if time_s is None:
            shifted.append(None)
            continue
        moved = float(time_s) + float(shift) / float(sampling_rate)
        shifted.append(moved if 0.0 <= moved <= duration_s else None)
    return shifted


def validation_scores(
    predictions: dict[str, list[float | None]],
    references: dict[str, list[float | None]],
    tolerances: list[float],
    mae_tolerance: float,
) -> dict:
    """P and S P/R/F1 + MAE for a validation split."""
    scores = {}
    for phase in ("P", "S"):
        scores[phase] = score_phase_set(
            predictions.get(phase, []),
            references.get(phase, []),
            tolerances,
            mae_tolerance,
        )
    return scores


def combined_f1(scores: dict, tolerance_key: str = "at_0.2s") -> float:
    """Mean F1 over phases that have at least one reference, or 0."""
    values = []
    for phase in ("P", "S"):
        entry = scores.get(phase, {})
        if entry.get(tolerance_key, {}).get("n_reference", 0) > 0:
            values.append(float(entry[tolerance_key]["f1"]))
    return float(np.mean(values)) if values else 0.0


def reorder_components(
    waveforms: np.ndarray,
    stored_order: str = "ZNE",
    model_order: str = "ENZ",
) -> np.ndarray:
    """Reorder the channel axis to the pretrained model's expected order.

    The stored windows are ZNE (``component_order`` in train.h5), while
    SeisBench PhaseNet expects ENZ after its on-stream trace sorting. M3
    originally trained on ZNE and was evaluated on ENZ (a preprocessing bug);
    this helper makes the training distribution match inference.
    """
    if stored_order == model_order:
        return waveforms
    try:
        index = [stored_order.index(channel) for channel in model_order]
    except ValueError as exc:
        raise ValueError(
            f"cannot map {stored_order!r} to {model_order!r}"
        ) from exc
    return waveforms[:, index, :]


class EarlyStopping:
    """Stop after ``patience`` consecutive epochs without an improvement."""

    def __init__(self, patience: int = 2, min_delta: float = 0.0):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = -math.inf
        self.best_epoch: int | None = None
        self.bad_epochs = 0
        self.stopped = False

    def update(self, score: float, epoch: int) -> bool:
        """Record a score; return True if it is the new best."""
        if score > self.best + self.min_delta:
            self.best = float(score)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.stopped = True
        return False
