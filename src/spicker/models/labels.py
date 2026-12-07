"""Weak training labels and Gaussian 3-class targets (PRD §6 M3).

The train bucket carries two label sources:

* **Model weak labels** — the automatic-QC pass stored, for every adjudicated
  near-field window, each pretrained model's P/S offset from the catalog
  arrival. These are not gold: no cross-model agreement gate was applied to
  train windows. They are the only labels in this project with sub-second
  timing information.
* **Catalog labels** — USGS origin + TauP/iasp91 theoretical arrivals. The M1
  report measured a multi-second 1-D bias (only ~31 % of gold windows have a
  catalog P within 0.5 s of the model consensus), so they are off by default.

A phase label is the confidence-weighted mean of the largest cluster of model
picks agreeing within ``agreement_s`` (2-of-3 when available, single-model
otherwise). Single-model labels get a wider Gaussian because they are less
trusted; GPD-only S picks are excluded from the label pool (GPD S is the
weakest of the six model/phase combinations on LOMO gold).
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_MODELS = ("phasenet", "eqtransformer", "gpd")


def _number(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def phase_candidates(
    record: dict,
    phase: str,
    models: tuple[str, ...] | list[str] = DEFAULT_MODELS,
    min_confidence: float = 0.05,
) -> list[tuple[str, float, float]]:
    """(model, offset_from_catalog_s, confidence) for each usable model pick."""
    key = phase.lower()
    candidates = []
    for model in models:
        offset = _number(record.get(f"{key}_off_{model}"))
        confidence = _number(record.get(f"{key}_conf_{model}"))
        if offset is None:
            continue
        if confidence is None:
            confidence = 0.0
        if confidence < float(min_confidence):
            continue
        candidates.append((str(model), offset, confidence))
    return candidates


def largest_cluster(
    candidates: list[tuple[str, float, float]], tolerance_s: float
) -> list[tuple[str, float, float]]:
    """Largest set of mutually agreeing picks.

    Ties are broken by total confidence, then by model name so the choice is
    deterministic.
    """
    best: list[tuple[str, float, float]] = []
    best_key = (-1, -1.0)
    # Alphabetical order makes the tie-break (first model wins) deterministic.
    for _, anchor, _ in sorted(candidates, key=lambda item: item[0]):
        cluster = [item for item in candidates if abs(item[1] - anchor) <= tolerance_s]
        key = (len(cluster), sum(item[2] for item in cluster))
        if key > best_key:
            best, best_key = cluster, key
    return best


def weak_phase_label(
    record: dict,
    phase: str,
    *,
    models: tuple[str, ...] | list[str] = DEFAULT_MODELS,
    min_confidence: float = 0.05,
    agreement_s: float = 0.15,
    min_models: int = 1,
    excluded_models: tuple[str, ...] | list[str] = (),
    allow_catalog: bool = False,
) -> tuple[float | None, str, int]:
    """Return ``(time_s, source, n_models)`` in the stored-window frame.

    ``source`` is ``consensus`` (two or more models agree), ``single`` (one
    model), ``catalog`` (TauP fallback) or ``none``. ``time_s`` is relative to
    the window start and is returned even when it falls outside the window;
    callers decide whether a truncated target is meaningful.

    ``min_models`` > 1 discards the whole model label when the largest
    agreeing cluster is smaller (used by the consensus-only experiment).
    """
    candidates = phase_candidates(record, phase, models, min_confidence)
    excluded = {str(model) for model in excluded_models}
    if excluded:
        candidates = [item for item in candidates if item[0] not in excluded]
    catalog = _number(record.get(f"{phase.lower()}_cat_offset_s"))
    if candidates:
        if catalog is None:
            return None, "none", 0
        cluster = largest_cluster(candidates, agreement_s)
        if len(cluster) < int(min_models):
            if allow_catalog and catalog is not None:
                return catalog, "catalog", 0
            return None, "none", 0
        offset = float(np.mean([item[1] for item in cluster]))
        source = "consensus" if len(cluster) >= 2 else "single"
        return catalog + offset, source, len(cluster)
    if allow_catalog and catalog is not None:
        return catalog, "catalog", 0
    return None, "none", 0


def gaussian_target(
    n_samples: int,
    time_s: float | None,
    sampling_rate: float,
    sigma_s: float,
) -> np.ndarray:
    """Unnormalised Gaussian class curve with a peak of 1.0 at the label."""
    target = np.zeros(int(n_samples), dtype=np.float32)
    if time_s is None or sigma_s <= 0.0 or not math.isfinite(float(time_s)):
        return target
    center = float(time_s) * float(sampling_rate)
    sigma = float(sigma_s) * float(sampling_rate)
    if sigma <= 0.0:
        return target
    if center < -3.0 * sigma or center > (n_samples - 1) + 3.0 * sigma:
        return target
    samples = np.arange(int(n_samples), dtype=np.float32)
    curve = np.exp(-0.5 * ((samples - center) / sigma) ** 2)
    curve = curve.astype(np.float32)
    curve[curve < 1e-6] = 0.0
    return curve


def build_target(
    n_samples: int,
    p_time: float | None,
    s_time: float | None,
    *,
    sampling_rate: float,
    sigma_p_s: float,
    sigma_s_s: float,
) -> np.ndarray:
    """3 x n soft target for classes noise / P / S (PhaseNet convention).

    Each sample's class probabilities sum to one. A phase that is not labelled
    or whose Gaussian is entirely outside the window leaves a zero channel,
    i.e. the window is treated as noise-only for that phase.
    """
    p = gaussian_target(n_samples, p_time, sampling_rate, sigma_p_s)
    s = gaussian_target(n_samples, s_time, sampling_rate, sigma_s_s)
    noise = np.clip(1.0 - p - s, 0.0, 1.0)
    target = np.stack([noise, p, s], axis=0)
    total = target.sum(axis=0, keepdims=True)
    return (target / np.maximum(total, 1e-6)).astype(np.float32)


def sigma_for_source(source: str, sigmas: dict) -> float:
    if source == "consensus":
        return float(sigmas["consensus"])
    if source == "single":
        return float(sigmas["single"])
    if source == "catalog":
        return float(sigmas["catalog"])
    return 0.0


def label_phase(
    record: dict,
    phase: str,
    phase_config: dict,
    global_config: dict,
) -> tuple[float | None, str, int, float]:
    """Apply the configured per-phase policy; return time/source/n/sigma."""
    time_s, source, n_models = weak_phase_label(
        record,
        phase,
        models=global_config.get("models", DEFAULT_MODELS),
        min_confidence=float(global_config.get("min_confidence", 0.05)),
        agreement_s=float(global_config.get("agreement_s", 0.15)),
        min_models=int(phase_config.get("min_models", 1)),
        excluded_models=phase_config.get("excluded_models", ()),
        allow_catalog=bool(
            phase_config.get("allow_catalog", global_config.get("allow_catalog", False))
        ),
    )
    sigma = sigma_for_source(source, global_config.get("sigma_s", {}))
    return time_s, source, n_models, sigma


def inside_window(time_s: float | None, duration_s: float) -> bool:
    return time_s is not None and 0.0 <= float(time_s) <= float(duration_s) + 1e-6
