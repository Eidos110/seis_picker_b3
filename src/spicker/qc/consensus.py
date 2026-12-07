"""Consensus rules, bucket assignment and LOMO gold flags (PRD §4.2)."""

from __future__ import annotations

import math
from itertools import combinations


def _valid(value: float | None) -> bool:
    return value is not None and not math.isnan(float(value))


def _abs_valid(value: float | None) -> float | None:
    return abs(float(value)) if _valid(value) else None


def evaluate_consensus(
    picks: dict[str, dict],
    config: dict,
    models: list[str] | None = None,
) -> dict:
    """Evaluate one window against the configured consensus rules.

    ``picks[model]`` must contain ``p_offset`` and ``s_offset`` in seconds
    relative to the catalog (TauP) arrival; missing picks are ``None``/NaN.

    Returns flags plus the primary bucket (``gold`` or ``train``); ambiguous
    windows are a subset of train and are flagged in ``ambiguous`` so the
    caller can write the transparent audit copy.
    """
    consensus = config["consensus"]
    models = list(models or consensus["models"])
    cross_tol = float(consensus["cross_model_tolerance_s"])
    strict_tol = float(consensus["catalog_tolerance_s"])
    assoc_tol = float(consensus["catalog_association_tolerance_s"])
    min_models = int(consensus["min_models_agree"])
    same_pair = bool(consensus.get("require_same_pair_both_phases", True))

    p = {
        key: picks.get(key, {}).get("p_offset")
        for key in models
    }
    s = {
        key: picks.get(key, {}).get("s_offset")
        for key in models
    }
    p_valid = [key for key in models if _valid(p[key])]
    s_valid = [key for key in models if _valid(s[key])]

    pairs_cross: list[tuple[str, str]] = []
    pairs_assoc: list[tuple[str, str]] = []
    pairs_strict: list[tuple[str, str]] = []
    p_pairs: list[tuple[str, str]] = []
    s_pairs: list[tuple[str, str]] = []

    for first, second in combinations(models, 2):
        if _valid(p[first]) and _valid(p[second]):
            if abs(float(p[first]) - float(p[second])) <= cross_tol:
                p_pairs.append((first, second))
        if _valid(s[first]) and _valid(s[second]):
            if abs(float(s[first]) - float(s[second])) <= cross_tol:
                s_pairs.append((first, second))

        if same_pair:
            if (
                _valid(p[first])
                and _valid(p[second])
                and _valid(s[first])
                and _valid(s[second])
                and abs(float(p[first]) - float(p[second])) <= cross_tol
                and abs(float(s[first]) - float(s[second])) <= cross_tol
            ):
                pairs_cross.append((first, second))
                if (
                    abs(float(p[first])) <= assoc_tol
                    and abs(float(p[second])) <= assoc_tol
                    and abs(float(s[first])) <= assoc_tol
                    and abs(float(s[second])) <= assoc_tol
                ):
                    pairs_assoc.append((first, second))
                if (
                    abs(float(p[first])) <= strict_tol
                    and abs(float(p[second])) <= strict_tol
                    and abs(float(s[first])) <= strict_tol
                    and abs(float(s[second])) <= strict_tol
                ):
                    pairs_strict.append((first, second))

    if not same_pair:
        # Phase-wise fallback (kept configurable for ablations).
        pairs_cross = sorted(set(p_pairs) & set(s_pairs))
        for first, second in pairs_cross:
            if (
                abs(float(p[first])) <= assoc_tol
                and abs(float(p[second])) <= assoc_tol
                and abs(float(s[first])) <= assoc_tol
                and abs(float(s[second])) <= assoc_tol
            ):
                pairs_assoc.append((first, second))
            if (
                abs(float(p[first])) <= strict_tol
                and abs(float(p[second])) <= strict_tol
                and abs(float(s[first])) <= strict_tol
                and abs(float(s[second])) <= strict_tol
            ):
                pairs_strict.append((first, second))

    cross_pass = len(pairs_cross) > 0
    gold = len(pairs_assoc) > 0
    gold_strict = len(pairs_strict) > 0

    # LOMO: gold for a model is built from the pair that excludes it.
    lomo = {key: False for key in models}
    lomo_strict = {key: False for key in models}
    for first, second in pairs_assoc:
        for key in models:
            if key not in (first, second):
                lomo[key] = True
    for first, second in pairs_strict:
        for key in models:
            if key not in (first, second):
                lomo_strict[key] = True

    reasons: list[str] = []
    if len(p_valid) < min_models:
        reasons.append("missing_p")
    if len(s_valid) < min_models:
        reasons.append("missing_s")
    if len(p_valid) >= min_models and not p_pairs:
        reasons.append("p_disagree")
    if len(s_valid) >= min_models and not s_pairs:
        reasons.append("s_disagree")
    if not cross_pass and not reasons:
        reasons.append("cross_model_disagree")

    pair_models = ";".join(f"{first}+{second}" for first, second in pairs_cross)
    assoc_models = ";".join(f"{first}+{second}" for first, second in pairs_assoc)
    strict_models = ";".join(f"{first}+{second}" for first, second in pairs_strict)

    return {
        "bucket": "gold" if gold else "train",
        "cross_model_pass": cross_pass,
        "catalog_assoc_pass": gold,
        "catalog_strict_pass": gold_strict,
        "ambiguous": not cross_pass,
        "train_clean": cross_pass and not gold,
        "gold_lomo_ready": gold and any(lomo.values()),
        "pair_models": pair_models,
        "pair_assoc_models": assoc_models,
        "pair_strict_models": strict_models,
        "lomo_phasenet": bool(lomo.get("phasenet")),
        "lomo_eqtransformer": bool(lomo.get("eqtransformer")),
        "lomo_gpd": bool(lomo.get("gpd")),
        "lomo_strict_phasenet": bool(lomo_strict.get("phasenet")),
        "lomo_strict_eqtransformer": bool(lomo_strict.get("eqtransformer")),
        "lomo_strict_gpd": bool(lomo_strict.get("gpd")),
        "n_models_p": len(p_valid),
        "n_models_s": len(s_valid),
        "min_p_diff": _min_pair_diff(p, models),
        "min_s_diff": _min_pair_diff(s, models),
        "reasons": reasons,
    }


def unassessed_verdict() -> dict:
    """Verdict for a physics-pass window outside the stratified QC sample."""
    return {
        "bucket": "train",
        "cross_model_pass": False,
        "catalog_assoc_pass": False,
        "catalog_strict_pass": False,
        "ambiguous": False,
        "train_clean": False,
        "gold_lomo_ready": False,
        "pair_models": "",
        "pair_assoc_models": "",
        "pair_strict_models": "",
        "lomo_phasenet": False,
        "lomo_eqtransformer": False,
        "lomo_gpd": False,
        "lomo_strict_phasenet": False,
        "lomo_strict_eqtransformer": False,
        "lomo_strict_gpd": False,
        "n_models_p": 0,
        "n_models_s": 0,
        "min_p_diff": None,
        "min_s_diff": None,
        "reasons": ["not_qc_sampled"],
    }


def _min_pair_diff(values: dict[str, float | None], models: list[str]) -> float | None:
    diffs = []
    for first, second in combinations(models, 2):
        if _valid(values.get(first)) and _valid(values.get(second)):
            diffs.append(abs(float(values[first]) - float(values[second])))
    return round(min(diffs), 4) if diffs else None


def strict_catalog_verdict(
    picks: dict[str, dict], config: dict, models: list[str] | None = None
) -> dict:
    """Diagnostics for PRD's strict ±0.15 s catalog tolerance.

    Kept separate because YS/ZB have no analyst picks and 1-D TauP arrivals are
    biased by seconds; the headline gold bucket uses catalog association.
    """
    models = list(models or config["consensus"]["models"])
    tol = float(config["consensus"]["catalog_tolerance_s"])
    p_ok = [
        key
        for key in models
        if _valid(picks.get(key, {}).get("p_offset"))
        and abs(float(picks[key]["p_offset"])) <= tol
    ]
    s_ok = [
        key
        for key in models
        if _valid(picks.get(key, {}).get("s_offset"))
        and abs(float(picks[key]["s_offset"])) <= tol
    ]
    return {
        "strict_p_models": p_ok,
        "strict_s_models": s_ok,
        "strict_catalog_pass": len(p_ok) >= 2 and len(s_ok) >= 2,
    }
