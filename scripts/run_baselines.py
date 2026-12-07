#!/usr/bin/env python
"""M2 baselines: B0 STA/LTA, B1 PhaseNet zero-shot, B2 EQTransformer zero-shot.

Gold sets are LOMO (PRD §4.2): each model is scored on gold built by the other
two models, so a model never evaluates a gold set it helped build.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from spicker.data.extractor import (  # noqa: E402
    cut_exact,
    download_event_stream,
    resample_station,
    select_station_traces,
)
from spicker.eval.goldset import evaluate_items, load_gold  # noqa: E402
from spicker.eval.lomo import gold_for_model  # noqa: E402
from spicker.eval.streams import best_picks, stored_stream  # noqa: E402
from spicker.models.sta_lta import pick_b0  # noqa: E402
from spicker.qc.physics import component_letter  # noqa: E402


def compute_b0(
    gold: dict,
    all_items: list[dict],
    data_config: dict,
    baseline_config: dict,
    cache_path: Path,
    log_every: int = 25,
) -> dict[str, dict]:
    cache = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"B0 cache: {len(cache):,} windows")
    union: dict[str, dict] = {}
    for item in all_items:
        record = item["record"]
        union[record["window_id"]] = record
    pending = [record for identifier, record in union.items() if identifier not in cache]
    if not pending:
        return cache
    print(f"B0: downloading 60 s windows for {len(pending):,} gold records")
    client = Client("IRIS", timeout=data_config["download"]["timeout_s"])
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in pending:
        groups.setdefault((record["network"], record["event_id"]), []).append(record)
    started = time.perf_counter()
    for index, ((network, event_id), records) in enumerate(groups.items(), start=1):
        first = records[0]
        event = {
            "event_id": event_id,
            "time": UTCDateTime(first["event_time"]),
            "latitude": float(first["event_latitude"]),
            "longitude": float(first["event_longitude"]),
            "depth_km": float(first["event_depth_km"]),
            "magnitude": float(first["magnitude"]),
        }
        try:
            stream = download_event_stream(client, event, data_config, network)
        except Exception as exc:
            print(f"  B0 download failed {event_id}: {type(exc).__name__}: {exc}")
            stream = None
        if stream is None:
            for record in records:
                cache[record["window_id"]] = {"p": None, "s": None}
            continue
        for record in records:
            traces = []
            for prefix in data_config["networks"][network]["prefixes"]:
                traces = select_station_traces(stream, record["station"], prefix)
                if len(traces) == 3:
                    break
            if len(traces) != 3:
                cache[record["window_id"]] = {"p": None, "s": None}
                continue
            prepared = resample_station(traces, 100.0)
            p_catalog = UTCDateTime(record["p_catalog_utc"])
            window = cut_exact(prepared, p_catalog - 15.0, 6001)
            if window is None:
                cache[record["window_id"]] = {"p": None, "s": None}
                continue
            by_component = {
                component_letter(trace): trace for trace in window
            }
            waveform = np.stack(
                [by_component[key].data for key in ("Z", "N", "E")]
            )
            trigger = pick_b0(waveform, p_catalog - 15.0, baseline_config)
            cache[record["window_id"]] = {
                "p": trigger.p_time.timestamp if trigger.p_time is not None else None,
                "s": trigger.s_time.timestamp if trigger.s_time is not None else None,
                "p_ratio": trigger.p_ratio,
                "s_ratio": trigger.s_ratio,
            }
        if index % log_every == 0:
            cache_path.write_text(
                json.dumps(cache, ensure_ascii=False), encoding="utf-8", newline="\n"
            )
            elapsed = time.perf_counter() - started
            print(
                f"  B0 events {index}/{len(groups)}, windows {len(cache):,}, "
                f"{len(cache) / elapsed:.1f} win/s"
            )
    cache_path.write_text(
        json.dumps(cache, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    return cache


def compute_model_picks(
    model_key: str,
    items: list[dict],
    gold: dict,
    baseline_config: dict,
    qc_config: dict,
    cache_path_all: Path,
) -> dict[str, dict]:
    all_cache = {}
    if cache_path_all.exists():
        all_cache = json.loads(cache_path_all.read_text(encoding="utf-8"))
    cache = all_cache.setdefault(model_key, {})
    pending = [item for item in items if item["record"]["window_id"] not in cache]
    if not pending:
        return cache

    from seisbench import models as seisbench_models

    class_name = {
        "phasenet": "PhaseNet",
        "eqtransformer": "EQTransformer",
        "gpd": "GPD",
    }[model_key]
    model = getattr(seisbench_models, class_name).from_pretrained("original")
    model.eval()
    min_confidence = float(qc_config["consensus"]["min_pick_confidence"])
    started = time.perf_counter()
    for index, item in enumerate(pending, start=1):
        record = item["record"]
        waveform, scale, _ = gold["by_id"][record["window_id"]]
        stream = stored_stream(
            record, waveform, scale, pad=(model_key == "eqtransformer")
        )
        kwargs = {}
        if model_key == "gpd" and qc_config["consensus"].get("gpd_stride"):
            kwargs["stride"] = int(qc_config["consensus"]["gpd_stride"])
        try:
            picks = model.classify(stream, **kwargs).picks
            cache[record["window_id"]] = best_picks(picks, min_confidence)
        except Exception as exc:
            cache[record["window_id"]] = {
                "p": None,
                "s": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if index % 50 == 0:
            cache_path_all.write_text(
                json.dumps(all_cache, ensure_ascii=False),
                encoding="utf-8",
                newline="\n",
            )
            elapsed = time.perf_counter() - started
            print(f"  {model_key}: {len(cache):,} windows, {len(cache) / elapsed:.1f} win/s")
    cache_path_all.write_text(
        json.dumps(all_cache, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    return cache


def bin_label(value: float, edges: list[float]) -> str:
    for low, high in zip(edges, edges[1:]):
        if low <= value < high:
            return f"{low:g}-{high:g}"
    return f">={edges[-1]:g}"


def stratify(
    items: list[dict],
    predictions: dict[str, dict],
    edges: list[float],
    field: str,
    config: dict,
) -> dict:
    buckets: dict[str, list[dict]] = {}
    for item in items:
        value = float(item["record"].get(field) or 0.0)
        buckets.setdefault(bin_label(value, edges), []).append(item)
    output = {}
    for label, subset in sorted(buckets.items()):
        result = evaluate_items(subset, predictions, config)
        output[label] = {
            "n": result["n"],
            "P_f1_0.2": result["P"]["at_0.2s"]["f1"],
            "S_f1_0.2": result["S"]["at_0.2s"]["f1"],
            "P_mae": result["P"]["mae"]["mae_s"],
            "S_mae": result["S"]["mae"]["mae_s"],
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--baseline", default="configs/baseline.yaml")
    parser.add_argument("--qc", default="configs/qc.yaml")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--skip-b0", action="store_true")
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    gold = load_gold(data_dir / "gold.h5")
    records = gold["records"]
    baseline_config = yaml.safe_load((ROOT / args.baseline).read_text(encoding="utf-8"))
    qc_config = yaml.safe_load((ROOT / args.qc).read_text(encoding="utf-8"))
    data_config = yaml.safe_load((ROOT / args.data).read_text(encoding="utf-8"))

    sets = {
        "gold_PhaseNet": gold_for_model(records, "phasenet"),
        "gold_EQTransformer": gold_for_model(records, "eqtransformer"),
        "gold_GPD": gold_for_model(records, "gpd"),
    }
    print({key: len(value) for key, value in sets.items()})
    all_items = [item for values in sets.values() for item in values]

    tmp_dir = data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    b0_cache_path = tmp_dir / "m2_b0_picks.json"
    if args.skip_b0:
        b0 = {}
    else:
        b0 = compute_b0(gold, all_items, data_config, baseline_config, b0_cache_path)
    model_cache_path = tmp_dir / "m2_model_picks.json"
    model_counts = {
        "phasenet": sets["gold_PhaseNet"],
        "eqtransformer": sets["gold_EQTransformer"],
        "gpd": sets["gold_GPD"],
    }
    model_picks = {}
    for model_key, items in model_counts.items():
        model_picks[model_key] = compute_model_picks(
            model_key, items, gold, baseline_config, qc_config, model_cache_path
        )

    specs = [
        ("gold_PhaseNet", "phasenet", "B1 PhaseNet"),
        ("gold_EQTransformer", "eqtransformer", "B2 EQTransformer"),
        ("gold_GPD", "gpd", "GPD (bonus)"),
    ]
    rows = []
    for set_name, model_key, label in specs:
        items = sets[set_name]
        b0_score = evaluate_items(items, b0, baseline_config)
        # B0 is a P-only STA/LTA baseline; S is deliberately not attempted.
        b0_score["S"] = {"not_attempted": True}
        rows.append(
            {
                "model": "B0 STA/LTA",
                "gold_set": set_name,
                "n": b0_score["n"],
                **b0_score,
            }
        )
        model_score = evaluate_items(items, model_picks[model_key], baseline_config)
        rows.append(
            {
                "model": label,
                "gold_set": set_name,
                "n": model_score["n"],
                **model_score,
            }
        )

    # Stratification for the two headline neural baselines and B0.
    snr_edges = [0.0, 10.0, 20.0, 30.0, 999.0]
    distance_edges = [0.0, 0.5, 1.0, 1.5, 1.8]
    stratification = {}
    for set_name, model_key, label in specs:
        items = sets[set_name]
        stratification[f"B0@{set_name}"] = {
            "snr": stratify(items, b0, snr_edges, "snr_db", baseline_config),
            "distance": stratify(items, b0, distance_edges, "distance_deg", baseline_config),
        }
        for field in ("snr", "distance"):
            for item in stratification[f"B0@{set_name}"][field].values():
                item["S_f1_0.2"] = None
        stratification[f"{label}@{set_name}"] = {
            "snr": stratify(
                items, model_picks[model_key], snr_edges, "snr_db", baseline_config
            ),
            "distance": stratify(
                items,
                model_picks[model_key],
                distance_edges,
                "distance_deg",
                baseline_config,
            ),
        }

    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": 42,
        "b0_config": baseline_config["b0_sta_lta"],
        "metrics_config": baseline_config["metrics"],
        "lomo_counts": {key: len(value) for key, value in sets.items()},
        "rows": rows,
        "stratification": stratification,
        "notes": {
            "b0_waveform": "60 s re-download, P at ~15 s, causal LTA 10 s",
            "b1_waveform": "stored 30 s gold window",
            "b2_waveform": "stored 30 s zero-padded to 60 s",
            "gpd_waveform": "stored 30 s, stride 0.5 s",
            "references": "mean of the two non-evaluated models' M1 QC picks",
        },
    }
    out_path = ROOT / "results" / "M2-metrics.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(output["lomo_counts"], indent=2))
    for row in rows:
        s_item = row["S"].get("at_0.2s") if isinstance(row["S"], dict) else None
        s_f1 = s_item["f1"] if s_item else float("nan")
        print(
            f"{row['model']:<24s} n={row['n']:4d} "
            f"P F1@.1={row['P']['at_0.1s']['f1']:.3f} "
            f"F1@.2={row['P']['at_0.2s']['f1']:.3f} "
            f"MAE={row['P']['mae']['mae_s']} | "
            f"S F1@.2={s_f1:.3f}"
        )
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
