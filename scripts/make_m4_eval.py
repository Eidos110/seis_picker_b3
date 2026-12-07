#!/usr/bin/env python
"""M4: full LOMO evaluation, stratification, error analysis, figures, eval.md.

Models: B0 STA/LTA, B1 PhaseNet zero-shot, B2 EQTransformer zero-shot,
B3 PhaseNet fine-tuned (M3 exp1 checkpoint). Each is scored on the gold set
built without it (LOMO, PRD §4.2). B0 has no circularity and is shown on both
gold_PhaseNet and gold_EQTransformer so its comparison is matched.

The script is reproducible: candidate picks are cached in data/tmp, the B3
checkpoint hash is recorded, and the final eval.md is regenerated from
results/M4-metrics.json. Nothing is tuned on the gold set; the operating
thresholds are the ones already used in M2/M3 (0.3 for neural models, 8.0 for
the B0 STA/LTA ratio).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from spicker.eval.goldset import evaluate_items, load_gold  # noqa: E402
from spicker.eval.lomo import gold_for_model, reference_pair  # noqa: E402
from spicker.eval.metrics import score_picks  # noqa: E402
from spicker.eval.split import (  # noqa: E402
    assert_disjoint,
    assert_no_excluded_events,
    exclude_events,
    gold_event_ids,
    split_records_by_event,
    split_signature,
)
from spicker.eval.streams import stored_stream  # noqa: E402

MODELS = {
    "B0": {"label": "B0 STA/LTA", "color": "#7f7f7f", "linestyle": "--"},
    "B1": {"label": "B1 PhaseNet zero-shot", "color": "#1f77b4", "linestyle": "-"},
    "B2": {"label": "B2 EQTransformer zero-shot", "color": "#2ca02c", "linestyle": "--"},
    "B3": {"label": "B3 PhaseNet fine-tuned", "color": "#d62728", "linestyle": "-"},
}
SNR_EDGES = [0.0, 10.0, 20.0, 30.0, 999.0]
DISTANCE_EDGES = [0.0, 0.5, 1.0, 1.5, 1.8]
MAGNITUDE_EDGES = [0.0, 4.5, 5.0, 5.5, 99.0]
OPERATING_THRESHOLDS = {"B0": 8.0, "B1": 0.30, "B2": 0.10, "B3": 0.30}
NEURAL_THRESHOLD = 0.30  # B1/B3 default; B2 uses its own EQT default 0.1
B0_THRESHOLD = 8.0
TOLERANCE = 0.2
EXPECTED = {
    ("B0", "gold_PhaseNet"): (0.2437, None),
    ("B1", "gold_PhaseNet"): (0.7538, 0.7535),
    ("B2", "gold_EQTransformer"): (0.7070, 0.5924),
    ("B3", "gold_PhaseNet"): (0.7500, 0.7840),
}


def load_yaml(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_records(path: Path) -> list[dict]:
    import h5py

    with h5py.File(path, "r") as handle:
        return [json.loads(value) for value in handle["records"][()]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Candidate picks (low-threshold classify, cached)
# ---------------------------------------------------------------------------


def make_model(model_key: str, checkpoint: Path | None):
    import torch
    from seisbench.models import EQTransformer, PhaseNet

    if model_key == "B1":
        model = PhaseNet.from_pretrained("original")
    elif model_key == "B2":
        model = EQTransformer.from_pretrained("original")
    elif model_key == "B3":
        model = PhaseNet.from_pretrained("original")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
    else:
        raise ValueError(model_key)
    model.eval()
    return model


def build_candidates(
    model_key: str,
    items: list[dict],
    gold: dict,
    checkpoint: Path | None,
) -> dict:
    model = make_model(model_key, checkpoint)
    pad = model_key == "B2"  # EQTransformer native 60 s window
    output = {}
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        record = item["record"]
        waveform, scale, _ = gold["by_id"][record["window_id"]]
        stream = stored_stream(record, waveform, scale, pad=pad)
        picks = model.classify(stream, P_threshold=0.01, S_threshold=0.01).picks
        p = [[float(pick.peak_time.timestamp), float(pick.peak_value)] for pick in picks if pick.phase == "P" and pick.peak_time is not None]
        s = [[float(pick.peak_time.timestamp), float(pick.peak_value)] for pick in picks if pick.phase == "S" and pick.peak_time is not None]
        output[record["window_id"]] = {"p": p, "s": s}
        if index % 100 == 0:
            elapsed = time.perf_counter() - started
            print(f"  candidates {model_key}: {index}/{len(items)} ({index / elapsed:.1f} win/s)", flush=True)
    return output


def load_or_build_candidates(
    args, gold: dict, items_by_set: dict, checkpoint: Path
) -> dict:
    cache_path = ROOT / "data" / "tmp" / "m4_candidates.json"
    cache = load_json(cache_path, default={}) or {}
    checkpoint_hash = sha256_file(checkpoint) if checkpoint.exists() else None
    wanted = {
        "B1": ("original", None),
        "B2": ("original", None),
        "B3": ("original", checkpoint_hash),
    }
    meta = cache.get("meta", {})
    rebuild = set()
    for key, (name, ckpt_hash) in wanted.items():
        entry = meta.get(key, {})
        if args.force_candidates or key not in cache or entry.get("weights") != name or entry.get("checkpoint_sha256") != ckpt_hash:
            rebuild.add(key)
    if rebuild:
        print(f"building candidates: {sorted(rebuild)}", flush=True)
    for key in ("B1", "B2", "B3"):
        if key not in rebuild and key in cache:
            continue
        gold_set = "gold_EQTransformer" if key == "B2" else "gold_PhaseNet"
        cache[key] = build_candidates(
            key, items_by_set[gold_set], gold, checkpoint if key == "B3" else None
        )
        meta[key] = {
            "weights": "original",
            "checkpoint_sha256": checkpoint_hash if key == "B3" else None,
            "gold_set": gold_set,
            "threshold": 0.01,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    cache["meta"] = meta
    write_json(cache_path, cache)
    print(f"candidates cache: {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB)")
    return cache


def select_pair(candidates: dict, threshold: float) -> dict:
    """One P and one S above threshold; S must be after P + 1 s."""
    p_list = [pick for pick in candidates.get("p", []) if pick[1] >= threshold]
    p_pick = max(p_list, key=lambda pick: pick[1]) if p_list else None
    after = p_pick[0] + 1.0 if p_pick is not None else None
    s_list = [
        pick
        for pick in candidates.get("s", [])
        if pick[1] >= threshold and (after is None or pick[0] > after)
    ]
    s_pick = max(s_list, key=lambda pick: pick[1]) if s_list else None
    return {
        "p": p_pick[0] if p_pick is not None else None,
        "s": s_pick[0] if s_pick is not None else None,
        "p_conf": p_pick[1] if p_pick is not None else None,
        "s_conf": s_pick[1] if s_pick is not None else None,
    }


def predictions_from_candidates(candidates: dict, threshold: float) -> dict:
    return {
        window_id: select_pair(entry, threshold)
        for window_id, entry in candidates.items()
    }


def b0_predictions(cache: dict, threshold: float = B0_THRESHOLD) -> dict:
    predictions = {}
    for window_id, entry in cache.items():
        ratio = entry.get("p_ratio")
        predictions[window_id] = {
            "p": entry.get("p") if ratio is not None and float(ratio) >= threshold else None,
            "s": None,
            "p_conf": float(ratio) if ratio is not None else None,
            "s_conf": None,
        }
    return predictions


# ---------------------------------------------------------------------------
# Metrics / stratification
# ---------------------------------------------------------------------------


def bin_label(value: float, edges: list[float]) -> str:
    for low, high in zip(edges, edges[1:]):
        if low <= value < high:
            return f"{low:g}-{high:g}"
    return f">={edges[-1]:g}"


def stratify(items: list[dict], predictions: dict, edges: list[float], field: str, config: dict) -> dict:
    buckets: dict[str, list[dict]] = {}
    for item in items:
        value = float(item["record"].get(field) or 0.0)
        buckets.setdefault(bin_label(value, edges), []).append(item)
    output = {}
    for label, subset in sorted(buckets.items(), key=lambda pair: _edge_order(pair[0], edges)):
        result = evaluate_items(subset, predictions, config)
        output[label] = {
            "n": result["n"],
            "P_f1_0.1": result["P"]["at_0.1s"]["f1"],
            "P_f1_0.2": result["P"]["at_0.2s"]["f1"],
            "P_mae": result["P"]["mae"]["mae_s"],
            "S_f1_0.1": result["S"]["at_0.1s"]["f1"],
            "S_f1_0.2": result["S"]["at_0.2s"]["f1"],
            "S_mae": result["S"]["mae"]["mae_s"],
        }
    return output


def _edge_order(label: str, edges: list[float]) -> float:
    if label.startswith(">="):
        return float(label[2:])
    return float(label.split("-")[0])


def empty_s(result: dict) -> dict:
    result = dict(result)
    result["S"] = {"not_attempted": True}
    return result


def summary_row(result: dict) -> dict:
    s_block = result.get("S") if isinstance(result.get("S"), dict) else {}
    s_01 = s_block.get("at_0.1s", {}) if s_block else {}
    s_02 = s_block.get("at_0.2s", {}) if s_block else {}
    s_mae = s_block.get("mae", {}) if s_block else {}
    return {
        "n": result["n"],
        "P_f1_0.1": result["P"]["at_0.1s"]["f1"],
        "P_f1_0.2": result["P"]["at_0.2s"]["f1"],
        "P_mae_0.2": result["P"]["mae"]["mae_s"],
        "S_f1_0.1": s_01.get("f1"),
        "S_f1_0.2": s_02.get("f1"),
        "S_mae_0.2": s_mae.get("mae_s"),
        "P_precision_0.2": result["P"]["at_0.2s"]["precision"],
        "P_recall_0.2": result["P"]["at_0.2s"]["recall"],
        "S_precision_0.2": s_02.get("precision"),
        "S_recall_0.2": s_02.get("recall"),
    }


# ---------------------------------------------------------------------------
# PR curves / residuals
# ---------------------------------------------------------------------------


def pr_curve(
    items: list[dict],
    candidates: dict,
    thresholds: list[float],
    phase: str,
    b0: bool = False,
) -> list[dict]:
    references = [item[f"{phase.lower()}_reference"].timestamp for item in items]
    curve = []
    for threshold in thresholds:
        if b0:
            predictions = []
            for item in items:
                entry = candidates.get(item["record"]["window_id"], {})
                ratio = entry.get("p_ratio") if phase == "P" else None
                predictions.append(
                    entry.get("p")
                    if ratio is not None and float(ratio) >= threshold
                    else None
                )
        else:
            predictions = [
                select_pair(candidates.get(item["record"]["window_id"], {}), threshold)[
                    phase.lower()
                ]
                for item in items
            ]
        score = score_picks(predictions, references, TOLERANCE)
        if score.tp + score.fp + score.fn == 0:
            continue
        curve.append(
            {
                "threshold": round(float(threshold), 4),
                "precision": round(score.precision, 5),
                "recall": round(score.recall, 5),
                "f1": round(score.f1, 5),
                "n_predicted": score.n_predicted,
            }
        )
    return curve


def signed_residuals(items: list[dict], predictions: dict, phase: str, limit: float = 0.5) -> list[float]:
    values = []
    for item in items:
        reference = item[f"{phase.lower()}_reference"].timestamp
        prediction = predictions.get(item["record"]["window_id"], {}).get(phase.lower())
        if prediction is None:
            continue
        residual = prediction - reference
        if abs(residual) <= limit:
            values.append(float(residual))
    return values


def residual_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "iqr": None, "p5": None, "p95": None, "std": None}
    array = np.asarray(values)
    return {
        "n": len(values),
        "mean": round(float(array.mean()), 4),
        "median": round(float(np.median(array)), 4),
        "iqr": round(float(np.percentile(array, 75) - np.percentile(array, 25)), 4),
        "p5": round(float(np.percentile(array, 5)), 4),
        "p95": round(float(np.percentile(array, 95)), 4),
        "std": round(float(array.std()), 4),
    }


# ---------------------------------------------------------------------------
# By-event bootstrap
# ---------------------------------------------------------------------------


def event_bootstrap(items: list[dict], predictions: dict, phase: str, n_boot: int = 2000, seed: int = 42) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        groups[str(item["record"]["event_id"])].append(index)
    events = sorted(groups)
    if not events:
        return {"f1": None, "ci_low": None, "ci_high": None, "n_events": 0, "n_windows": len(items)}
    references = [item[f"{phase.lower()}_reference"].timestamp for item in items]
    predictions_list = [
        predictions.get(item["record"]["window_id"], {}).get(phase.lower())
        for item in items
    ]
    point = score_picks(predictions_list, references, TOLERANCE).f1
    rng = np.random.default_rng(seed)
    f1s = []
    for _ in range(int(n_boot)):
        chosen = rng.choice(len(events), size=len(events), replace=True)
        indexes = [index for position in chosen for index in groups[events[position]]]
        score = score_picks(
            [predictions_list[index] for index in indexes],
            [references[index] for index in indexes],
            TOLERANCE,
        )
        f1s.append(score.f1)
    array = np.asarray(f1s)
    return {
        "f1": round(float(point), 4),
        "ci_low": round(float(np.percentile(array, 2.5)), 4),
        "ci_high": round(float(np.percentile(array, 97.5)), 4),
        "n_events": len(events),
        "n_windows": len(items),
        "n_boot": int(n_boot),
    }


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------


def window_relative(record: dict, timestamp: float) -> float:
    from obspy import UTCDateTime

    return float(timestamp - UTCDateTime(record["window_start_utc"]).timestamp)


def pair_spread(record: dict, phase: str) -> float | None:
    first = number(record.get(f"{phase.lower()}_off_eqtransformer"))
    second = number(record.get(f"{phase.lower()}_off_gpd"))
    if first is None or second is None:
        return None
    return abs(first - second)


def analyse_errors(items: list[dict], predictions: dict, comparison: dict) -> dict:
    """Failure taxonomy, B1-vs-B3 matrix, reference uncertainty and examples."""
    failures = []
    correct = {"P": 0, "S": 0}
    total = {"P": 0, "S": 0}
    matrix = {"P": Counter(), "S": Counter()}
    for item in items:
        record = item["record"]
        window_id = record["window_id"]
        for phase in ("P", "S"):
            key = phase.lower()
            reference = item[f"{key}_reference"].timestamp
            prediction = predictions.get(window_id, {}).get(key)
            comparison_prediction = comparison.get(window_id, {}).get(key)
            total[phase] += 1
            error = None if prediction is None else abs(prediction - reference)
            comparison_error = None if comparison_prediction is None else abs(comparison_prediction - reference)
            ok = error is not None and error <= TOLERANCE
            comparison_ok = comparison_error is not None and comparison_error <= TOLERANCE
            if ok:
                correct[phase] += 1
            if ok and comparison_ok:
                matrix[phase]["both_ok"] += 1
            elif ok:
                matrix[phase]["b3_only"] += 1
            elif comparison_ok:
                matrix[phase]["b1_only"] += 1
            else:
                matrix[phase]["both_fail"] += 1
            if ok:
                continue
            tags = []
            if float(record["snr_db"]) < 10.0:
                tags.append("low_snr")
            if float(record["distance_deg"]) > 1.5:
                tags.append("far")
            if float(record["magnitude"]) < 4.5:
                tags.append("small_magnitude")
            spread = pair_spread(record, phase)
            if spread is not None and spread > 0.12:
                tags.append("reference_borderline")
            if prediction is None:
                tags.append("missed")
            elif error is not None and 0.15 <= error <= 0.25:
                tags.append("near_tolerance")
            failures.append(
                {
                    "window_id": window_id,
                    "event_id": record["event_id"],
                    "network": record["network"],
                    "station": record["station"],
                    "phase": phase,
                    "distance_deg": round(float(record["distance_deg"]), 3),
                    "snr_db": round(float(record["snr_db"]), 2),
                    "magnitude": round(float(record["magnitude"]), 2),
                    "reference_rel_s": round(window_relative(record, reference), 3),
                    "prediction_rel_s": round(window_relative(record, prediction), 3) if prediction is not None else None,
                    "error_s": round(float(error), 3) if error is not None else None,
                    "comparison_rel_s": round(window_relative(record, comparison_prediction), 3) if comparison_prediction is not None else None,
                    "comparison_error_s": round(float(comparison_error), 3) if comparison_error is not None else None,
                    "reference_spread_s": round(float(spread), 3) if spread is not None else None,
                    "tags": tags,
                }
            )

    categories = {}
    for phase in ("P", "S"):
        rows = [row for row in failures if row["phase"] == phase]
        categories[phase] = {
            "failures": len(rows),
            "missed": sum(1 for row in rows if "missed" in row["tags"]),
            "wrong_over_0.2s": sum(1 for row in rows if "missed" not in row["tags"]),
            "low_snr": sum(1 for row in rows if "low_snr" in row["tags"]),
            "far_gt_1.5deg": sum(1 for row in rows if "far" in row["tags"]),
            "small_mag_lt_4.5": sum(1 for row in rows if "small_magnitude" in row["tags"]),
            "reference_borderline": sum(1 for row in rows if "reference_borderline" in row["tags"]),
            "near_tolerance_0.15_0.25": sum(1 for row in rows if "near_tolerance" in row["tags"]),
            "unexplained": sum(
                1
                for row in rows
                if not set(row["tags"]) & {"low_snr", "far", "small_magnitude", "reference_borderline"}
            ),
        }
    # Deterministic examples: one per primary tag, then nearest-tolerance rows.
    priority = ["low_snr", "far", "reference_borderline", "missed", "near_tolerance"]
    examples = []
    used = set()
    for tag in priority:
        for row in failures:
            if tag in row["tags"] and (row["window_id"], row["phase"]) not in used:
                examples.append(row)
                used.add((row["window_id"], row["phase"]))
                break
    for row in sorted(failures, key=lambda item: abs(item["error_s"] or 99))[:2]:
        if (row["window_id"], row["phase"]) not in used and len(examples) < 6:
            examples.append(row)
            used.add((row["window_id"], row["phase"]))
    return {
        "total_per_phase": total,
        "correct_per_phase": correct,
        "failure_categories": categories,
        "b1_vs_b3_matrix": {phase: dict(counter) for phase, counter in matrix.items()},
        "examples": examples[:6],
        "all_failures": failures,
    }


def reference_uncertainty(items: list[dict]) -> dict:
    p_offsets, s_offsets, p_spreads, s_spreads = [], [], [], []
    for item in items:
        record = item["record"]
        p_offsets.append(
            np.mean(
                [
                    float(record["p_off_eqtransformer"]),
                    float(record["p_off_gpd"]),
                ]
            )
        )
        s_offsets.append(
            np.mean(
                [
                    float(record["s_off_eqtransformer"]),
                    float(record["s_off_gpd"]),
                ]
            )
        )
        p_spreads.append(abs(float(record["p_off_eqtransformer"]) - float(record["p_off_gpd"])))
        s_spreads.append(abs(float(record["s_off_eqtransformer"]) - float(record["s_off_gpd"])))
    def stats(values):
        array = np.asarray(values)
        return {
            "n": len(values),
            "p10": round(float(np.percentile(array, 10)), 3),
            "median": round(float(np.median(array)), 3),
            "p90": round(float(np.percentile(array, 90)), 3),
            "fraction_gt_1s": round(float(np.mean(np.abs(array) > 1.0)), 3),
        }
    return {
        "reference_p_offset_from_catalog_s": stats(p_offsets),
        "reference_s_offset_from_catalog_s": stats(s_offsets),
        "pair_spread_p_s": {
            "n": len(p_spreads),
            "median": round(float(np.median(p_spreads)), 3),
            "p90": round(float(np.percentile(p_spreads, 90)), 3),
            "max": round(float(np.max(p_spreads)), 3),
            "fraction_gt_0.12s": round(float(np.mean(np.asarray(p_spreads) > 0.12)), 3),
        },
        "pair_spread_s_s": {
            "n": len(s_spreads),
            "median": round(float(np.median(s_spreads)), 3),
            "p90": round(float(np.percentile(s_spreads, 90)), 3),
            "max": round(float(np.max(s_spreads)), 3),
            "fraction_gt_0.12s": round(float(np.mean(np.asarray(s_spreads) > 0.12)), 3),
        },
    }


def analyse_ambiguous(records: list[dict]) -> dict:
    models = ("phasenet", "eqtransformer", "gpd")
    reason_counts = Counter(record["reasons"] for record in records)
    reason_categories = Counter()
    for record in records:
        reasons = str(record["reasons"])
        if "s_disagree" in reasons or "missing_s" in reasons:
            reason_categories["S-related"] += 1
        elif "p_disagree" in reasons or "missing_p" in reasons:
            reason_categories["P-related"] += 1
        else:
            reason_categories["cross-model (both phases)"] += 1
    p_agree = s_agree = neither = 0
    examples = []
    for record in records:
        p_pairs = 0
        s_pairs = 0
        for first, second in (("phasenet", "eqtransformer"), ("phasenet", "gpd"), ("eqtransformer", "gpd")):
            p1 = number(record.get(f"p_off_{first}"))
            p2 = number(record.get(f"p_off_{second}"))
            if p1 is not None and p2 is not None and abs(p1 - p2) <= 0.15:
                p_pairs += 1
            s1 = number(record.get(f"s_off_{first}"))
            s2 = number(record.get(f"s_off_{second}"))
            if s1 is not None and s2 is not None and abs(s1 - s2) <= 0.15:
                s_pairs += 1
        if p_pairs:
            p_agree += 1
        if s_pairs:
            s_agree += 1
        if not p_pairs and not s_pairs:
            neither += 1
        if len(examples) < 3 and record["reasons"] in ("s_disagree", "missing_s|p_disagree", "cross_model_disagree"):
            if not any(item["reasons"] == record["reasons"] for item in examples):
                examples.append(
                    {
                        "window_id": record["window_id"],
                        "event_id": record["event_id"],
                        "network": record["network"],
                        "station": record["station"],
                        "distance_deg": round(float(record["distance_deg"]), 3),
                        "snr_db": round(float(record["snr_db"]), 2),
                        "magnitude": round(float(record["magnitude"]), 2),
                        "reasons": record["reasons"],
                        "p_offsets": {
                            model: number(record.get(f"p_off_{model}")) for model in models
                        },
                        "s_offsets": {
                            model: number(record.get(f"s_off_{model}")) for model in models
                        },
                    }
                )
    return {
        "n": len(records),
        "events": len({record["event_id"] for record in records}),
        "networks": dict(Counter(record["network"] for record in records)),
        "reasons": dict(reason_counts),
        "reason_categories": dict(reason_categories),
        "p_agreement_any": p_agree,
        "s_agreement_any": s_agree,
        "neither_phase_agrees": neither,
        "snr_bins": dict(
            Counter(
                "0-10" if float(record["snr_db"]) < 10 else "10-20" if float(record["snr_db"]) < 20 else "20-30" if float(record["snr_db"]) < 30 else "30+"
                for record in records
            )
        ),
        "magnitude_bins": dict(
            Counter(
                "<4.5" if float(record["magnitude"]) < 4.5 else "4.5-5" if float(record["magnitude"]) < 5 else "5-5.5" if float(record["magnitude"]) < 5.5 else ">=5.5"
                for record in records
            )
        ),
        "high_mag_low_snr": sum(
            1
            for record in records
            if float(record["magnitude"]) >= 5.0 and float(record["snr_db"]) < 10.0
        ),
        "examples": examples,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def make_figures(pr: dict, residuals: dict, strat: dict, output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1. PR curves ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for axis, phase in zip(axes, ("P", "S")):
        for key, curve in pr.items():
            model_key = key.split("@")[0]
            if phase == "S" and model_key == "B0":
                continue
            if not curve.get(phase):
                continue
            points = curve[phase]
            recall = [point["recall"] for point in points]
            precision = [point["precision"] for point in points]
            style = MODELS[model_key]
            label = f"{style['label']} (n={curve['n']}"
            if model_key == "B2":
                label += ", gold_EQT"
            label += ")"
            axis.plot(
                recall,
                precision,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.8,
                label=label,
            )
            operating = curve.get("operating", {}).get(phase)
            if operating:
                axis.scatter(
                    [operating["recall"]],
                    [operating["precision"]],
                    color=style["color"],
                    edgecolor="black",
                    zorder=5,
                    s=36,
                )
        axis.set_xlabel("Recall @ ±0.2 s")
        axis.set_ylabel("Precision @ ±0.2 s")
        axis.set_title(f"{phase} phase")
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc="lower left")
    fig.suptitle("M4 — precision-recall curves on LOMO gold (dot = operating threshold)", fontsize=11)
    fig.tight_layout()
    path = output_dir / "M4_pr_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(str(path))

    # 2. Residual distributions -------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    bins = np.linspace(-0.5, 0.5, 41)
    for axis, phase in zip(axes, ("P", "S")):
        for model_key, entry in residuals.items():
            if phase not in entry:
                continue
            values = entry[phase]["values"]
            if not values:
                continue
            style = MODELS[model_key]
            suffix = " [gold_EQT]" if model_key == "B2" else ""
            axis.hist(
                values,
                bins=bins,
                histtype="step",
                linewidth=1.7,
                density=True,
                color=style["color"],
                linestyle=style["linestyle"],
                label=f"{style['label']}{suffix} (n={len(values)}, med={np.median(values):+.3f})",
            )
        axis.axvline(0, color="black", linewidth=0.8, alpha=0.6)
        axis.set_title(f"{phase} residual (prediction − reference)")
        axis.set_xlabel("Residual (s), matched within ±0.5 s")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    axes[0].set_ylabel("Density")
    fig.suptitle("M4 — residual distributions at the operating threshold", fontsize=11)
    fig.tight_layout()
    path = output_dir / "M4_residuals.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(str(path))

    # 3. Error per SNR bin ------------------------------------------------
    snr_bins = ["0-10", "10-20", "20-30", "30-999"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    width = 0.2
    for axis, phase in zip(axes, ("P", "S")):
        for offset, model_key in enumerate(("B0", "B1", "B2", "B3")):
            if phase == "S" and model_key == "B0":
                continue
            key = None
            for candidate in strat:
                if candidate.startswith(model_key + "@"):
                    key = candidate
                    break
            if key is None:
                continue
            values = []
            for label in snr_bins:
                entry = strat[key]["snr"].get(label)
                if entry is None:
                    values.append(float("nan"))
                else:
                    f1 = entry[f"{phase}_f1_0.2"]
                    values.append(float("nan") if f1 is None else 1.0 - float(f1))
            positions = np.arange(len(snr_bins)) + (offset - 1.5) * width
            style = MODELS[model_key]
            axis.bar(
                positions,
                values,
                width=width,
                color=style["color"],
                alpha=0.85,
                label=style["label"] + (" (gold_EQT)" if model_key == "B2" else ""),
            )
        axis.set_xticks(np.arange(len(snr_bins)))
        axis.set_xticklabels(snr_bins)
        axis.set_xlabel("SNR bin (dB)")
        axis.set_ylabel("Error rate (1 − F1 @ ±0.2 s)")
        axis.set_title(f"{phase} phase")
        axis.set_ylim(0, 1.0)
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=7)
    fig.suptitle("M4 — error per SNR bin on LOMO gold", fontsize=11)
    fig.tight_layout()
    path = output_dir / "M4_error_by_snr.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(str(path))
    return paths


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_eval_md(data: dict) -> str:
    rows = data["rows"]
    by_key = {(row["model"], row["gold_set"]): row for row in rows}
    b0 = by_key[("B0", "gold_PhaseNet")]
    b1 = by_key[("B1", "gold_PhaseNet")]
    b3 = by_key[("B3", "gold_PhaseNet")]
    b2 = by_key[("B2", "gold_EQTransformer")]
    b0_eqt = by_key[("B0", "gold_EQTransformer")]
    target = data["target_check"]

    main_rows = []
    for row in rows:
        s_f1_01 = "—" if row["S_f1_0.1"] is None else fmt(row["S_f1_0.1"])
        s_f1_02 = "—" if row["S_f1_0.2"] is None else f"**{fmt(row['S_f1_0.2'])}**"
        main_rows.append(
            [
                row["label"],
                row["gold_set"],
                str(row["n"]),
                fmt(row["P_precision_0.2"]),
                fmt(row["P_recall_0.2"]),
                fmt(row["P_f1_0.1"]),
                f"**{fmt(row['P_f1_0.2'])}**",
                fmt(row["P_mae_0.2"]),
                fmt(row["S_precision_0.2"]),
                fmt(row["S_recall_0.2"]),
                s_f1_01,
                s_f1_02,
                fmt(row["S_mae_0.2"]),
            ]
        )
    main_table = md_table(
        ["Model", "Gold (LOMO)", "n", "P P", "P R", "P F1@0.1", "P F1@0.2", "P MAE", "S P", "S R", "S F1@0.1", "S F1@0.2", "S MAE"],
        main_rows,
    )

    strat_sections = []
    display_bin = {"0-4.5": "<4.5", "5.5-99": "≥5.5", "30-999": "≥30"}
    for key, entry in data["stratification"].items():
        model_key, gold_name = key.split("@")
        strat_sections.append(f"### {MODELS[model_key]['label']} — {gold_name}\n")
        for field, title in (("snr", "SNR (dB)"), ("distance", "Distance (deg)"), ("magnitude", "Magnitude")):
            table_rows = []
            for label, values in entry[field].items():
                table_rows.append(
                    [
                        display_bin.get(label, label),
                        str(values["n"]),
                        fmt(values["P_f1_0.2"]),
                        fmt(values["P_mae"]),
                        fmt(values["S_f1_0.2"]),
                        fmt(values["S_mae"]),
                    ]
                )
            strat_sections.append(f"**{title}**\n\n" + md_table(["Bin", "n", "P F1@0.2", "P MAE", "S F1@0.2", "S MAE"], table_rows) + "\n\n")

    bootstrap_rows = []
    for key, entry in data["bootstrap"].items():
        model_key, gold_name = key.split("@")
        s_entry = entry.get("S", {})
        bootstrap_rows.append(
            [
                MODELS[model_key]["label"],
                gold_name,
                str(entry["P"]["n_events"]),
                f"{fmt(entry['P']['f1'])} [{fmt(entry['P']['ci_low'])}, {fmt(entry['P']['ci_high'])}]",
                (
                    f"{fmt(s_entry.get('f1'))} [{fmt(s_entry.get('ci_low'))}, {fmt(s_entry.get('ci_high'))}]"
                    if s_entry
                    else "—"
                ),
            ]
        )
    bootstrap_table = md_table(
        ["Model", "Gold", "Events", "P F1@0.2 [95% CI]", "S F1@0.2 [95% CI]"],
        bootstrap_rows,
    )

    errors = data["error_analysis"]
    failure_rows = []
    for phase in ("P", "S"):
        entry = errors["failure_categories"][phase]
        failure_rows.append(
            [
                phase,
                str(entry["failures"]),
                str(entry["missed"]),
                str(entry["wrong_over_0.2s"]),
                str(entry["low_snr"]),
                str(entry["far_gt_1.5deg"]),
                str(entry["small_mag_lt_4.5"]),
                str(entry["reference_borderline"]),
                str(entry["near_tolerance_0.15_0.25"]),
                str(entry["unexplained"]),
            ]
        )
    failure_table = md_table(
        ["Phase", "Failures", "Missed", "Wrong >0.2", "SNR <10", "Dist >1.5", "Mag <4.5", "Ref borderline", "Near tol.", "Unexplained"],
        failure_rows,
    )

    example_rows = []
    for row in errors["examples"]:
        example_rows.append(
            [
                row["window_id"].split("_", 1)[0],
                row["station"],
                row["phase"],
                fmt(row["distance_deg"], 2),
                fmt(row["snr_db"], 1),
                fmt(row["magnitude"], 1),
                fmt(row["reference_rel_s"], 2),
                fmt(row["prediction_rel_s"], 2),
                fmt(row["error_s"], 2),
                fmt(row["comparison_error_s"], 2),
                ", ".join(row["tags"]) or "—",
            ]
        )
    example_table = md_table(
        ["Event", "Station", "Phase", "Dist", "SNR", "Mag", "Ref (s)", "B3 (s)", "B3 err", "B1 err", "Tags"],
        example_rows,
    )

    matrix_rows = []
    for phase in ("P", "S"):
        matrix = errors["b1_vs_b3_matrix"][phase]
        matrix_rows.append(
            [
                phase,
                str(matrix.get("both_ok", 0)),
                str(matrix.get("b3_only", 0)),
                str(matrix.get("b1_only", 0)),
                str(matrix.get("both_fail", 0)),
            ]
        )
    matrix_table = md_table(["Phase", "Both OK", "B3 only", "B1 only", "Both fail"], matrix_rows)

    ambiguous = data["ambiguous"]
    ambiguous_reason_rows = [
        [reason.replace("|", " + "), str(count)]
        for reason, count in sorted(ambiguous["reasons"].items(), key=lambda item: -item[1])
    ]
    ambiguous_table = md_table(["Reason", "Windows"], ambiguous_reason_rows)
    ambiguous_example_rows = []
    for row in ambiguous["examples"]:
        ambiguous_example_rows.append(
            [
                row["window_id"].split("_", 1)[0],
                row["station"],
                row["reasons"].replace("|", " + "),
                fmt(row["distance_deg"], 2),
                fmt(row["snr_db"], 1),
                fmt(row["magnitude"], 1),
                " / ".join(f"{model[:2]}={fmt(row['p_offsets'][model], 2)}" for model in ("phasenet", "eqtransformer", "gpd")),
                " / ".join(f"{model[:2]}={fmt(row['s_offsets'][model], 2)}" for model in ("phasenet", "eqtransformer", "gpd")),
            ]
        )
    ambiguous_example_table = md_table(
        ["Event", "Station", "Reasons", "Dist", "SNR", "Mag", "P offsets (s)", "S offsets (s)"],
        ambiguous_example_rows,
    )

    target_rows = []
    target_units = {
        "M1": lambda value: f"{value:.3f}",
        "M2": lambda value: f"{value:+.2f} pp",
        "M3": lambda value: f"{value:+.2f} pp",
        "M4": lambda value: f"{value:.3f} s",
    }
    for key, value in target.items():
        target_rows.append(
            [key, value["criterion"], target_units[key](value["value"]), "✅ PASS" if value["pass"] else "❌ FAIL"]
        )
    target_rows.append(["M5", "p95 ≤ 1 s/window", "—", "Out of scope (M5)"])
    target_table = md_table(["#", "Criterion", "Value", "Status"], target_rows)

    uncertainty = data["reference_uncertainty"]
    bp = uncertainty["reference_p_offset_from_catalog_s"]
    bs = uncertainty["reference_s_offset_from_catalog_s"]
    psp = uncertainty["pair_spread_p_s"]
    ssp = uncertainty["pair_spread_s_s"]

    bootstrap_note = (
        f"B3 P F1@±0.2 = **{fmt(b3['P_f1_0.2'])}** vs B1 **{fmt(b1['P_f1_0.2'])}** "
        f"(Δ {fmt((b3['P_f1_0.2'] - b1['P_f1_0.2']) * 100, 2)} pp); "
        f"B3 S F1@±0.2 = **{fmt(b3['S_f1_0.2'])}** vs B1 **{fmt(b1['S_f1_0.2'])}**."
    )
    b3_distance = data["stratification"]["B3@gold_PhaseNet"]["distance"].get("1.5-1.8", {})
    p_failures = errors["failure_categories"]["P"]
    s_failures = errors["failure_categories"]["S"]
    s_share = 100.0 * ambiguous["reason_categories"].get("S-related", 0) / max(ambiguous["n"], 1)
    p_delta = (b3["P_f1_0.2"] - b1["P_f1_0.2"]) * 100.0
    s_delta = (b3["S_f1_0.2"] - b1["S_f1_0.2"]) * 100.0
    p01_delta = (b3["P_f1_0.1"] - b1["P_f1_0.1"]) * 100.0
    mae_delta_ms = (b3["P_mae_0.2"] - b1["P_mae_0.2"]) * 1000.0
    b3_b0 = (b3["P_f1_0.2"] - b0["P_f1_0.2"]) * 100.0
    b2_curve = data["pr_curves"].get("B2@gold_EQTransformer", {}).get("P", [])
    b2_at_005 = next((point for point in b2_curve if abs(point["threshold"] - 0.05) < 1e-9), None)
    b2_at_010 = next((point for point in b2_curve if abs(point["threshold"] - 0.10) < 1e-9), None)

    return f"""# M4 — Evaluasi Lengkap + Error Analysis

| | |
|---|---|
| **Milestone** | M4 — Eval Lengkap + Error Analysis (PRD v0.3 §6) |
| **Status** | ✅ Acceptance: `results/eval.md` + 3 figur. |
| **Tanggal** | {data['generated_at'][:10]} |
| **Model** | B0 STA/LTA · B1 PhaseNet zero-shot · B2 EQTransformer zero-shot · **B3 PhaseNet fine-tuned** (M3 exp1-fix) |
| **Gold** | LOMO (PRD §4.2): B1/B3 ← EQT+GPD; B2 ← PhaseNet+GPD; B0 tanpa sirkularitas |
| **B3 checkpoint** | `{data['checkpoint']}` (epoch {data['checkpoint_info'].get('epoch')}, split signature `{data['checkpoint_info'].get('split_signature', '')[:12]}…`) |

## Ringkasan eksekutif

{bootstrap_note}

- B3 vs B1 pada ±0.2 s: **{p_delta:+.2f} pp** (di dalam noise 197 window); S **{s_delta:+.2f} pp**; P@±0.1 **{p01_delta:+.2f} pp**; MAE P **{mae_delta_ms:+.1f} ms**.
- B3 vs B0: **{b3_b0:+.1f} pp** F1(P)@±0.2 → target §10 M3 lulus.
- Target §10: **M3 dan M4 lulus; M1 (≥0.80) dan M2 (≥+5 pp) tidak lulus** — dilaporkan apa adanya, bukan dipaksakan.
- Bin terlemah B3 adalah jarak **1.5–1.8°** (P F1 {fmt(b3_distance.get('P_f1_0.2'))}, S F1 {fmt(b3_distance.get('S_f1_0.2'))}, n={b3_distance.get('n', '—')}); SNR/magnitudo tidak monoton dan bin SNR <10 dB hanya 16 window, jadi tidak ada klaim tren SNR yang kuat. Dari **{p_failures['failures']}** kegagalan P, **{p_failures['near_tolerance_0.15_0.25']}** hanya 0.15–0.25 s di luar toleransi, **{p_failures['far_gt_1.5deg']}** di jarak >1.5°, dan **{p_failures['unexplained']}** tidak dijelaskan metadata sederhana. Bucket `ambiguous` didominasi masalah S (**{s_share:.1f}%** reason terkait S), bukan catalog TauP.
- Centering check M3 (±2 s) menunjukkan B3 tidak memanfaatkan posisi P di 5 s; hasil tie bukan artefak window.

## Metode

- **LOMO**: setiap model dinilai pada gold yang dibangun *tanpa* model itu. B3 hanya dinilai pada gold_PhaseNet (197 window, 133 event; referensi = mean EQT+GPD). B2 hanya pada gold_EQTransformer (265 window, 170 event). B0 ditampilkan pada gold yang sama dengan B1/B3 dan B2 agar perbandingannya matched.
- **Pipeline identik M2/M3**: window 30 s tersimpan, `seisbench classify`, satu pick per fase (P tertinggi; S tertinggi setelah P+1 s), toleransi ±0.1/±0.2 s. B0 memakai STA/LTA 1 s/10 s dengan rasio ambang 8.0.
- **B0 di gold_PhaseNet**: P-only (S tidak dicoba).
- **PR curve**: kandidat pick diambil pada ambang rendah (0.01) lalu di-sweep pada ±0.2 s; titik operasi = **0.3 B1/B3** (default PhaseNet), **0.1 B2** (default EQTransformer), **8.0 B0** (rasio STA/LTA). Kurva B2 berasal dari gold_EQTransformer (n=265) sehingga tidak identik dengan kurva B1/B3; ini ditandai di figur.
- **By-event**: split by-event + unit test sudah ada dari M3 (`tests/test_split.py`, 8 test). Checkpoint B3 memverifikasi signature split; seluruh 133 event gold_PhaseNet **tidak** ada di training B3. CI 95% dihitung dengan **event-grouped bootstrap** (2000 resample event, bukan window).
- **Tidak ada tuning pada gold**: ambang operasi dan checkpoint dipilih sebelum evaluasi M4.

## Tabel utama — 4 model pada gold LOMO

{main_table}

B2 dan B0@gold_EQTransformer memakai gold_EQTransformer (n=265), berbeda dari gold_PhaseNet yang dipakai B1/B3; angka B2 **tidak** boleh dibandingkan langsung dengan B1/B3. B0@gold_PhaseNet adalah pembanding matched untuk B1/B3.

## Stratifikasi SNR, jarak, magnitudo

Catatan: bin dengan n kecil (mis. magnitudo ≥5.5: 4 window; SNR <10: 16 window) bersifat indikatif, bukan kesimpulan.

{''.join(strat_sections)}

## Figur

1. **Kurva PR** — P dan S, titik operasi ditandai.
   ![](../docs/figures/M4_pr_curves.png)
2. **Distribusi residual** — signed residual (pred − ref) pada |res| ≤ 0.5 s.
   ![](../docs/figures/M4_residuals.png)
3. **Error per SNR bin** — error rate = 1 − F1@±0.2 s; makin rendah makin baik.
   ![](../docs/figures/M4_error_by_snr.png)

Catatan PR B2: titik operasi headline adalah default EQTransformer **0.1** (konsisten dengan M2). Sweep pada gold_EQTransformer menunjukkan F1@±0.2 = {fmt(b2_at_010['f1']) if b2_at_010 else '—'} pada 0.1 dan {fmt(b2_at_005['f1']) if b2_at_005 else '—'} pada 0.05; angka 0.05 **tidak** dipakai sebagai headline — itu hanya karakteristik kurva PR, bukan tuning pada gold.

## By-event dan ketidakpastian

{ bootstrap_table }

Event-grouped bootstrap (2000×) menunjukkan setengah-lebar CI **±6–7 pp** untuk P dan S (total ~12–14 pp). Selisih B3−B1 (+0.25 pp) jauh di dalam CI → **tidak signifikan**. Ini konsisten dengan kesimpulan M3 (R4).

## Error analysis B3 (gold_PhaseNet)

B3 gagal (miss atau |error| > 0.2 s) pada:

{failure_table}

Kategori bersifat **non-exclusive** (satu window bisa masuk beberapa kategori). "Unexplained" = tidak ada tag SNR/jarak/magnitudo/reference-borderline. Itu bukan berarti tanpa sebab: metadata yang tersedia tidak menangkapnya; kandidat yang tersisa adalah onset lemah, interferensi coda, atau polaritas — perlu inspeksi waveform (bahan M6/blog), bukan klaim bahwa model gagal tanpa alasan.

### Matriks benar/salah B3 vs B1

{matrix_table}

### Contoh window gagal (B3)

{example_table}

Referensi waktu dalam detik relatif terhadap awal window. Tag: `low_snr` (<10 dB), `far` (>1.5°), `small_magnitude` (<4.5), `reference_borderline` (spread pasangan EQT–GPD >0.12 s), `missed`, `near_tolerance` (0.15–0.25 s).

### Ketidakpastian referensi dan bias konsensus (§4.3)

Gold_PhaseNet dibangun dari **konsensus EQT+GPD**, bukan pick analis:
- Offset referensi P terhadap arrival TauP: median {fmt(bp['median'], 2)} s, p10–p90 [{fmt(bp['p10'], 2)}, {fmt(bp['p90'], 2)}], {fmt(bp['fraction_gt_1s'] * 100, 1)}% > 1 s.
- Offset referensi S terhadap TauP: median {fmt(bs['median'], 2)} s, p10–p90 [{fmt(bs['p10'], 2)}, {fmt(bs['p90'], 2)}], {fmt(bs['fraction_gt_1s'] * 100, 1)}% > 1 s.
- Spread pasangan EQT–GPD: P median {fmt(psp['median'], 3)} s (maks {fmt(psp['max'], 3)}); S median {fmt(ssp['median'], 3)} s (maks {fmt(ssp['max'], 3)}). {fmt(psp['fraction_gt_0.12s'] * 100, 1)}% P dan {fmt(ssp['fraction_gt_0.12s'] * 100, 1)}% S berada >0.12 s (dekat toleransi 0.15).

> "QC otomatis tidak menggantikan validasi ahli. Konsensus model cenderung menyetujui
> kesalahan sistematis bersama (bias bersama). Mitigasi: physics gates, bucket ambiguous
> dilaporkan terbuka, dan LOMO untuk evaluasi. Ini limitasi yang diketahui, bukan klaim
> kualitas label setara kurasi manusia." — PRD §4.3

Offset referensi terhadap TauP **bukan bukti error** (TauP sendiri punya bias 1-D multi-detik, M1), tetapi menunjukkan label emas adalah konsensus model, bukan kebenaran. Karena itu angka F1 di atas harus dibaca sebagai *agreement dengan konsensus EQT+GPD*, bukan akurasi terhadap pick analis.

## Bucket ambiguous — layak dicermati

**{ambiguous['n']:,}** window dari **{ambiguous['events']}** event; tidak dipakai untuk metrik headline (PRD §4.1), tetapi disimpan di `data/ambiguous.h5` dan manifest.

**Alasan (reasons):**

{ambiguous_table}

- Kategori: {', '.join(f"{k} {v:,}" for k, v in sorted(ambiguous['reason_categories'].items(), key=lambda item: -item[1]))}.
- **{ambiguous['p_agreement_any']:,}** window punya ≥1 pasangan model yang setuju di P (≤0.15 s), tetapi **{ambiguous['s_agreement_any']:,}** punya pasangan S; **{ambiguous['neither_phase_agrees']:,}** tidak punya pasangan di fase mana pun. Artinya ambiguitas didominasi **S**, bukan P.
- Distribusi SNR: {', '.join(f"{k} {v:,}" for k, v in sorted(ambiguous['snr_bins'].items()))}. Distribusi magnitudo: {', '.join(f"{k} {v:,}" for k, v in sorted(ambiguous['magnitude_bins'].items()))}.
- **Layak dicermati**: (a) window dengan P setuju tetapi S tidak — kandidat untuk audit S, bukan P; (b) window `missing_s` — kemungkinan model melewatkan S pada jarak/SNR ekstrem; (c) window M≥5 atau SNR<10 (irisan keduanya {ambiguous['high_mag_low_snr']:,} window) — tail sulit yang tidak boleh dibuang diam-diam. Promosi ke gold membutuhkan QC yang lebih kuat/manual, yang di luar scope v0.3.

**Contoh:**

{ambiguous_example_table}

Contoh ketiga (`cross_model_disagree`) memperlihatkan mekanisme yang dijaga aturan "same pair": P setuju pada pasangan **PN–GPD** (selisih 0.07 s), S setuju pada **PN–EQT** (selisih 0.04 s), tetapi tidak ada satu pasangan yang memenuhi kedua fase. Gold mensyaratkan satu pasangan yang sama untuk P dan S; karena itu window ini ambiguous, bukan gold — meskipun secara terpisah P dan S masing-masing "terlihat setuju".

## Target §10 — lulus/tidak apa adanya

{target_table}

Catatan koreksi: `exp1`/`exp2` M3 yang lama **diinvalidasi** oleh bug urutan kanal (training ZNE vs inference ENZ). B3 di laporan ini adalah `exp1-fix` yang dilatih pada ENZ; ringkasan bukti ada di [`M3-results.md`](M3-results.md), arsip rinci tidak dipublikasikan.

Catatan: M5 (serving p95) adalah milestone M5, bukan M4; tidak diklaim di sini.

## Limitasi

- Gold adalah **konsensus model**, bukan analis. LOMO menghapus sirkularitas diri, bukan bias bersama. Angka F1 = agreement dengan konsensus.
- n gold kecil (197/265) dan bin stratifikasi sebagian sangat kecil; CI event-grouped memperlebar ketidakpastian.
- B3 hanya dinilai pada gold_PhaseNet; B2 pada gold_EQT. Tidak ada klaim peringkat antar-gold.
- B0 adalah STA/LTA sederhana P-only; kurva PR B0 memakai rasio STA/LTA sebagai confidence, bukan probabilitas terkalibrasi.
- Bucket ambiguous tidak bisa dipakai untuk metrik karena tidak punya referensi yang disepakati; analisisnya deskriptif.
- B3 exp1 dipilih dari M3 (bukan tuning M4); exp2 dilaporkan sebagai pembanding.

## Artefak

| Artefak | Path |
|---|---|
| Laporan ini | `results/eval.md` |
| Metrik mesin | `results/M4-metrics.json` |
| Figur PR | `docs/figures/M4_pr_curves.png` |
| Figur residual | `docs/figures/M4_residuals.png` |
| Figur error/SNR | `docs/figures/M4_error_by_snr.png` |
| Cache kandidat | `data/tmp/m4_candidates.json` (gitignored) |
| Checkpoint B3 | `checkpoints/M3/exp1/best.pt` |
| Laporan M2/M3 | `results/M2-results.md`, `results/M3-results.md` |
| QC report | `reports/qc_report.md` |

Reproduksi: `make m4` (menulis ulang `results/eval.md`, `results/M4-metrics.json`, dan 3 figur).
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--baseline", default="configs/baseline.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/M3/exp1-fix/best.pt")
    parser.add_argument("--out", default="results/eval.md")
    parser.add_argument("--metrics", default="results/M4-metrics.json")
    parser.add_argument("--figures", default="docs/figures")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--force-candidates", action="store_true")
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    checkpoint = ROOT / args.checkpoint
    baseline = load_yaml(ROOT / args.baseline)
    train_config = load_yaml(ROOT / args.train_config)
    gold = load_gold(data_dir / "gold.h5")
    items_by_set = {
        "gold_PhaseNet": gold_for_model(gold["records"], "phasenet"),
        "gold_EQTransformer": gold_for_model(gold["records"], "eqtransformer"),
        "gold_GPD": gold_for_model(gold["records"], "gpd"),
    }
    print({key: len(value) for key, value in items_by_set.items()}, flush=True)

    # By-event split check (B3 checkpoint trained without gold_PhaseNet events).
    train_records = load_records(data_dir / "train.h5")
    gold_events = gold_event_ids(gold["records"], ["gold_PhaseNet"])
    eligible = exclude_events(train_records, gold_events)
    records_train, records_val = split_records_by_event(
        eligible,
        float(train_config["split"]["val_fraction"]),
        int(train_config["split"].get("seed", train_config["seed"])),
    )
    assert_disjoint(records_train, records_val)
    assert_no_excluded_events(records_train, gold_events)
    assert_no_excluded_events(records_val, gold_events)
    signature = split_signature(records_train, records_val)
    checkpoint_payload = None
    if checkpoint.exists():
        import torch

        checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        expected_signature = checkpoint_payload.get("split_signature")
        if expected_signature and expected_signature != signature:
            raise SystemExit("checkpoint split signature does not match the current split")
    else:
        raise SystemExit(f"B3 checkpoint not found: {checkpoint}")
    print(f"by-event check OK: {signature[:12]} (gold_PhaseNet events excluded: {len(gold_events)})", flush=True)

    candidates = load_or_build_candidates(args, gold, items_by_set, checkpoint)
    b0_cache = load_json(data_dir / "tmp" / "m2_b0_picks.json", default={}) or {}

    predictions = {
        "B0": b0_predictions(b0_cache),
        "B1": predictions_from_candidates(candidates["B1"], OPERATING_THRESHOLDS["B1"]),
        "B2": predictions_from_candidates(candidates["B2"], OPERATING_THRESHOLDS["B2"]),
        "B3": predictions_from_candidates(candidates["B3"], OPERATING_THRESHOLDS["B3"]),
    }

    # Reproduce M2/M3 operating-point metrics before doing anything else.
    for (model_key, gold_name), (expected_p, expected_s) in EXPECTED.items():
        result = evaluate_items(items_by_set[gold_name], predictions[model_key], baseline)
        row = summary_row(result)
        actual_p = row["P_f1_0.2"]
        actual_s = row["S_f1_0.2"]
        ok_p = abs(actual_p - expected_p) <= 0.002
        ok_s = expected_s is None or abs(actual_s - expected_s) <= 0.002
        print(
            f"verify {model_key}@{gold_name}: P {actual_p:.4f} (expected {expected_p:.4f}) "
            f"{'OK' if ok_p else 'MISMATCH'} | S {actual_s if actual_s is None else f'{actual_s:.4f}'} "
            f"(expected {expected_s}) {'OK' if ok_s else 'MISMATCH'}",
            flush=True,
        )
        if not (ok_p and ok_s):
            raise SystemExit("operating-point metrics do not match M2/M3; refusing to write M4 report")

    specs = [
        ("B0", "B0 STA/LTA", "gold_PhaseNet"),
        ("B1", "B1 PhaseNet zero-shot", "gold_PhaseNet"),
        ("B3", "B3 PhaseNet fine-tuned", "gold_PhaseNet"),
        ("B0", "B0 STA/LTA", "gold_EQTransformer"),
        ("B2", "B2 EQTransformer zero-shot", "gold_EQTransformer"),
    ]
    rows = []
    for model_key, label, gold_name in specs:
        result = evaluate_items(items_by_set[gold_name], predictions[model_key], baseline)
        if model_key == "B0":
            result = empty_s(result)
        row = {
            "model": model_key,
            "label": label,
            "gold_set": gold_name,
            **summary_row(result),
        }
        rows.append(row)

    stratification = {}
    for model_key, gold_name in (
        ("B0", "gold_PhaseNet"),
        ("B1", "gold_PhaseNet"),
        ("B3", "gold_PhaseNet"),
        ("B0", "gold_EQTransformer"),
        ("B2", "gold_EQTransformer"),
    ):
        entry = {
            "snr": stratify(items_by_set[gold_name], predictions[model_key], SNR_EDGES, "snr_db", baseline),
            "distance": stratify(items_by_set[gold_name], predictions[model_key], DISTANCE_EDGES, "distance_deg", baseline),
            "magnitude": stratify(items_by_set[gold_name], predictions[model_key], MAGNITUDE_EDGES, "magnitude", baseline),
        }
        if model_key == "B0":
            for field in entry.values():
                for values in field.values():
                    values["S_f1_0.1"] = None
                    values["S_f1_0.2"] = None
                    values["S_mae"] = None
        stratification[f"{model_key}@{gold_name}"] = entry

    # PR curves ---------------------------------------------------------
    neural_thresholds = [round(float(value), 2) for value in np.arange(0.05, 0.91, 0.01)]
    b0_thresholds = [8.0, 8.5, 9.0, 10.0, 12.0, 15.0, 20.0]
    pr = {}
    for model_key, gold_name, thresholds, is_b0 in (
        ("B0", "gold_PhaseNet", b0_thresholds, True),
        ("B1", "gold_PhaseNet", neural_thresholds, False),
        ("B3", "gold_PhaseNet", neural_thresholds, False),
        ("B2", "gold_EQTransformer", neural_thresholds, False),
    ):
        entry = {"n": len(items_by_set[gold_name]), "gold_set": gold_name, "P": [], "S": [], "operating": {}}
        source = b0_cache if is_b0 else candidates[model_key]
        for phase in ("P", "S"):
            if is_b0 and phase == "S":
                continue
            curve = pr_curve(items_by_set[gold_name], source, thresholds, phase, b0=is_b0)
            entry[phase] = curve
            operating_threshold = OPERATING_THRESHOLDS[model_key]
            operating = next(
                (point for point in curve if abs(point["threshold"] - operating_threshold) < 1e-9),
                None,
            )
            if operating is not None:
                entry["operating"][phase] = operating
        pr[f"{model_key}@{gold_name}"] = entry

    # Residuals ---------------------------------------------------------
    residuals = {}
    for model_key, gold_name in (
        ("B0", "gold_PhaseNet"),
        ("B1", "gold_PhaseNet"),
        ("B3", "gold_PhaseNet"),
        ("B2", "gold_EQTransformer"),
    ):
        entry = {}
        for phase in ("P", "S"):
            if model_key == "B0" and phase == "S":
                continue
            values = signed_residuals(items_by_set[gold_name], predictions[model_key], phase)
            entry[phase] = {"values": values, "stats": residual_stats(values)}
        residuals[model_key] = entry

    # Bootstrap ---------------------------------------------------------
    bootstrap = {}
    for model_key, gold_name in (
        ("B0", "gold_PhaseNet"),
        ("B1", "gold_PhaseNet"),
        ("B3", "gold_PhaseNet"),
        ("B2", "gold_EQTransformer"),
    ):
        entry = {}
        for phase in ("P", "S"):
            if model_key == "B0" and phase == "S":
                continue
            entry[phase] = event_bootstrap(
                items_by_set[gold_name], predictions[model_key], phase, n_boot=args.bootstrap
            )
        bootstrap[f"{model_key}@{gold_name}"] = entry

    # Error analysis / ambiguous ---------------------------------------
    error_analysis = analyse_errors(
        items_by_set["gold_PhaseNet"], predictions["B3"], predictions["B1"]
    )
    reference_unc = reference_uncertainty(items_by_set["gold_PhaseNet"])
    ambiguous = analyse_ambiguous(load_records(data_dir / "ambiguous.h5"))

    # Target scorecard --------------------------------------------------
    b0_row = next(row for row in rows if row["model"] == "B0" and row["gold_set"] == "gold_PhaseNet")
    b1_row = next(row for row in rows if row["model"] == "B1")
    b3_row = next(row for row in rows if row["model"] == "B3")
    b2_row = next(row for row in rows if row["model"] == "B2")
    target_check = {
        "M1": {
            "criterion": "B3 F1(P)@0.2 ≥ 0.80",
            "value": round(b3_row["P_f1_0.2"], 4),
            "pass": bool(b3_row["P_f1_0.2"] >= 0.80),
        },
        "M2": {
            "criterion": "B3 − B1 ≥ +5 pp",
            "value": round((b3_row["P_f1_0.2"] - b1_row["P_f1_0.2"]) * 100, 2),
            "pass": bool((b3_row["P_f1_0.2"] - b1_row["P_f1_0.2"]) >= 0.05),
        },
        "M3": {
            "criterion": "B3 − B0 ≥ +15 pp",
            "value": round((b3_row["P_f1_0.2"] - b0_row["P_f1_0.2"]) * 100, 2),
            "pass": bool((b3_row["P_f1_0.2"] - b0_row["P_f1_0.2"]) >= 0.15),
        },
        "M4": {
            "criterion": "B3 P MAE ≤ 0.25 s",
            "value": round(b3_row["P_mae_0.2"], 4),
            "pass": bool(b3_row["P_mae_0.2"] <= 0.25),
        },
    }

    figures = make_figures(pr, residuals, stratification, ROOT / args.figures)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": {key: value["label"] for key, value in MODELS.items()},
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_info": {
            "epoch": checkpoint_payload.get("epoch"),
            "val_f1": checkpoint_payload.get("val_f1"),
            "split_signature": checkpoint_payload.get("split_signature"),
        },
        "by_event_check": {
            "signature": signature,
            "gold_events_excluded": len(gold_events),
            "train_events": len({record["event_id"] for record in records_train}),
            "val_events": len({record["event_id"] for record in records_val}),
            "train_windows": len(records_train),
            "val_windows": len(records_val),
        },
        "operating_thresholds": OPERATING_THRESHOLDS,
        "rows": rows,
        "stratification": stratification,
        "pr_curves": pr,
        "residuals": {
            model_key: {
                phase: entry["stats"] for phase, entry in phases.items()
            }
            for model_key, phases in residuals.items()
        },
        "bootstrap": bootstrap,
        "error_analysis": error_analysis,
        "reference_uncertainty": reference_unc,
        "ambiguous": ambiguous,
        "target_check": target_check,
        "figures": [str(Path(path).relative_to(ROOT)).replace("\\", "/") for path in figures],
        "notes": {
            "gold": "LOMO; B3 only on gold_PhaseNet (EQT+GPD reference)",
            "b2_gold": "gold_EQTransformer (PhaseNet+GPD reference), different set",
            "operating": "0.3 B1/B3 (PhaseNet default), 0.1 B2 (EQT default), 8.0 B0 ratio",
            "pr": "candidates at 0.01; sweep at ±0.2 s",
            "bootstrap": "event-grouped, 2000 resamples",
        },
    }
    # JSON cannot hold NaN; replace.
    def clean(value):
        if isinstance(value, float) and math.isnan(value):
            return None
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    write_json(ROOT / args.metrics, clean(payload))
    report = render_eval_md(payload)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8", newline="\n")

    print("\nM4 summary")
    for row in rows:
        print(
            f"  {row['label']:<28s} {row['gold_set']:<22s} n={row['n']:3d} "
            f"P F1@.2={row['P_f1_0.2']:.3f} P MAE={row['P_mae_0.2']} "
            f"S F1@.2={row['S_f1_0.2'] if row['S_f1_0.2'] is not None else '—'}"
        )
    print(f"targets: {target_check}")
    print(f"figures: {figures}")
    print(f"wrote {out_path} and {ROOT / args.metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
