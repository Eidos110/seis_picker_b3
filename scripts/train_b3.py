#!/usr/bin/env python
"""M3: fine-tune PhaseNet (B3) on the weak-label train bucket.

Protocol (PRD §6 M3, §7, §11 R4):

* labels: automatic-QC model picks on the train bucket (never gold). Katalog
  (TauP) fallback is off by default because its measured error is multi-second.
* split: by event, deterministic; all gold_PhaseNet events are removed from
  training because that is the only gold set on which B3 is evaluated.
* loss: 3-class cross-entropy with Gaussian-smoothed P/S targets; augmentation
  = timing/position jitter, additive noise and per-component amplitude gain.
* CPU training, fixed seed, checkpoint every epoch, CSV curves, early stopping
  on validation F1.

Run with ``--measure`` first: it times real batches and projects the full run
without writing a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from spicker.eval.split import (  # noqa: E402
    assert_disjoint,
    assert_no_excluded_events,
    event_ids,
    exclude_events,
    gold_event_ids,
    split_records_by_event,
    split_signature,
    split_summary,
)
from spicker.models.augment import augment_batch  # noqa: E402
from spicker.models.labels import (  # noqa: E402
    inside_window,
    label_phase,
)
from spicker.models.train_utils import (  # noqa: E402
    EarlyStopping,
    batch_targets,
    combined_f1,
    picks_from_probabilities,
    reorder_components,
    shift_and_filter_times,
    validation_scores,
)

CURVE_FIELDS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_p_f1_0.1",
    "val_p_f1_0.2",
    "val_p_mae",
    "val_s_f1_0.1",
    "val_s_f1_0.2",
    "val_s_mae",
    "val_f1_combined",
    "early_stop_value",
    "is_best",
    "epoch_seconds",
    "timestamp",
]


@dataclass
class Entry:
    index: int
    window_id: str
    event_id: str
    p_time: float | None
    s_time: float | None
    sigma_p: float
    sigma_s: float
    p_source: str
    s_source: str
    p_models: int
    s_models: int


def load_records(path: Path) -> list[dict]:
    with h5py.File(path, "r") as handle:
        return [json.loads(value) for value in handle["records"][()]]


def load_bucket(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    with h5py.File(path, "r") as handle:
        waveforms = handle["waveforms"][:]
        scales = handle["scales"][:].astype(np.float32)
        records = [json.loads(value) for value in handle["records"][()]]
    return waveforms, scales, records


def _number(value) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_entries(
    records: list[dict],
    label_config: dict,
    sampling_rate: float,
    n_samples: int,
    record_indices: list[int] | None = None,
) -> tuple[list[Entry], dict]:
    """Apply the label policy and the phase-presence rule.

    A window is kept only if (a) at least one phase has a model label inside
    the window and (b) every unlabelled phase is *absent* from the window
    according to the catalog. Otherwise the missing phase would be supervised
    as noise while it is actually present -- a false negative we refuse to
    teach.

    ``record_indices`` maps ``records`` positions to the original bucket rows
    (needed because the split is a subset of train.h5).
    """
    duration = (n_samples - 1) / sampling_rate
    phase_config = label_config.get("phases", {})
    allowed_phases = phase_config.get("allow_catalog_phases", [])
    entries: list[Entry] = []
    stats = Counter()
    sources = Counter()
    for position, record in enumerate(records):
        index = record_indices[position] if record_indices is not None else position
        p_config = dict(phase_config.get("P", {}))
        s_config = dict(phase_config.get("S", {}))
        p_config.setdefault("allow_catalog", "P" in allowed_phases)
        s_config.setdefault("allow_catalog", "S" in allowed_phases)
        p_time, p_source, p_models, p_sigma = label_phase(
            record, "P", p_config, label_config
        )
        s_time, s_source, s_models, s_sigma = label_phase(
            record, "S", s_config, label_config
        )
        p_inside = inside_window(p_time, duration)
        s_inside = inside_window(s_time, duration)
        p_catalog = _number(record.get("p_cat_offset_s"))
        s_catalog = _number(record.get("s_cat_offset_s"))

        # A missing phase must be outside the stored window; otherwise the
        # window is ambiguous and is skipped instead of teaching a false
        # negative.
        if not p_inside:
            if p_catalog is None or 0.0 <= p_catalog <= duration:
                stats["dropped_p_present"] += 1
                continue
        if not s_inside:
            if s_catalog is None or 0.0 <= s_catalog <= duration:
                stats["dropped_s_present"] += 1
                continue
        if not p_inside and not s_inside:
            stats["dropped_no_label"] += 1
            continue

        if p_inside:
            sources[f"P:{p_source}"] += 1
        if s_inside:
            sources[f"S:{s_source}"] += 1
        entries.append(
            Entry(
                index=index,
                window_id=str(record["window_id"]),
                event_id=str(record["event_id"]),
                p_time=float(p_time) if p_inside else None,
                s_time=float(s_time) if s_inside else None,
                sigma_p=float(p_sigma) if p_inside else 0.0,
                sigma_s=float(s_sigma) if s_inside else 0.0,
                p_source=p_source if p_inside else "none",
                s_source=s_source if s_inside else "none",
                p_models=int(p_models) if p_inside else 0,
                s_models=int(s_models) if s_inside else 0,
            )
        )
        stats["kept"] += 1
    stats["input"] = len(records)
    stats["events_kept"] = len({entry.event_id for entry in entries})
    return entries, {"windows": dict(stats), "label_sources": dict(sources)}


def batch_waveforms(
    indices,
    entries: list[Entry],
    waveforms: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            waveforms[entries[int(index)].index].astype(np.float32)
            * scales[entries[int(index)].index]
            for index in indices
        ]
    )


def set_train_mode(model, config: dict) -> None:
    """Training mode, optionally with frozen BatchNorm running statistics.

    Fine-tuning on ~2.3k windows at batch size 16 makes BN statistics noisy;
    keeping the pretrained running stats avoids the confidence collapse
    observed without this guard.
    """
    model.train()
    if bool(config.get("freeze_batchnorm", False)):
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor, peak_weight: float = 0.0) -> torch.Tensor:
    """3-class CE with Gaussian soft targets, optionally peak-weighted.

    In a 30 s window only ~2 % of samples carry a phase target. Without the
    peak weight the noise class dominates and fine-tuning erodes pick
    confidence (smoke runs: val F1 fell as peaks dropped below the 0.3
    threshold). The weight is still cross-entropy with the same Gaussian
    targets -- only the sample weighting changes.
    """
    per_sample = -(target * F.log_softmax(logits, dim=1)).sum(dim=1)
    if peak_weight > 0.0:
        weight = 1.0 + float(peak_weight) * (target[:, 1, :] + target[:, 2, :])
        return (per_sample * weight).sum() / weight.sum()
    return per_sample.mean()


def train_epoch(
    model,
    entries: list[Entry],
    waveforms: np.ndarray,
    scales: np.ndarray,
    config: dict,
    optimizer,
    generator: torch.Generator,
    rng: np.random.Generator,
    max_steps: int | None = None,
    collect_times: list[float] | None = None,
) -> tuple[float, int]:
    set_train_mode(model, config)
    batch_size = int(config["batch_size"])
    n_samples = int(config["window_samples"])
    rate = float(config["sampling_rate_hz"])
    duration = (n_samples - 1) / rate
    order = rng.permutation(len(entries))
    if max_steps is not None:
        order = order[: int(max_steps) * batch_size]
    total_loss = 0.0
    windows = 0
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        started = time.perf_counter()
        x = torch.from_numpy(
            batch_waveforms(index, entries, waveforms, scales)
        )
        p_times = [entries[int(i)].p_time for i in index]
        s_times = [entries[int(i)].s_time for i in index]
        sigma_p = [entries[int(i)].sigma_p for i in index]
        sigma_s = [entries[int(i)].sigma_s for i in index]

        x_aug, shifts = augment_batch(
            x,
            config["augment"],
            lambda batch: model.annotate_batch_pre(batch, {}),
            rate,
            generator,
        )
        shifted_p = shift_and_filter_times(
            p_times, shifts.numpy(), rate, duration
        )
        shifted_s = shift_and_filter_times(
            s_times, shifts.numpy(), rate, duration
        )
        target = torch.from_numpy(
            batch_targets(
                shifted_p, shifted_s, sigma_p, sigma_s, n_samples, rate
            )
        )
        logits = model(x_aug)
        loss = soft_cross_entropy(
            logits, target, float(config.get("loss", {}).get("peak_weight", 0.0))
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config.get("grad_clip", 1.0))
        )
        optimizer.step()
        total_loss += float(loss.detach()) * x.shape[0]
        windows += x.shape[0]
        if collect_times is not None:
            collect_times.append(time.perf_counter() - started)
    return total_loss / max(windows, 1), windows


def evaluate(
    model,
    entries: list[Entry],
    waveforms: np.ndarray,
    scales: np.ndarray,
    config: dict,
    collect_times: list[float] | None = None,
) -> dict:
    model.eval()
    batch_size = int(config["batch_size"])
    n_samples = int(config["window_samples"])
    rate = float(config["sampling_rate_hz"])
    threshold = float(config["eval"]["pick_threshold"])
    tolerances = [float(value) for value in config["eval"]["tolerances_s"]]
    mae_tolerance = float(config["eval"]["mae_tolerance_s"])
    predictions: dict[str, list[float | None]] = {"P": [], "S": []}
    references: dict[str, list[float | None]] = {"P": [], "S": []}
    total_loss = 0.0
    windows = 0
    with torch.no_grad():
        for start in range(0, len(entries), batch_size):
            batch_entries = entries[start : start + batch_size]
            indices = list(range(start, min(start + batch_size, len(entries))))
            started = time.perf_counter()
            x = torch.from_numpy(
                batch_waveforms(indices, entries, waveforms, scales)
            )
            x = model.annotate_batch_pre(x, {})
            logits = model(x)
            target = torch.from_numpy(
                batch_targets(
                    [entry.p_time for entry in batch_entries],
                    [entry.s_time for entry in batch_entries],
                    [entry.sigma_p for entry in batch_entries],
                    [entry.sigma_s for entry in batch_entries],
                    n_samples,
                    rate,
                )
            )
            loss = soft_cross_entropy(
                logits, target, float(config.get("loss", {}).get("peak_weight", 0.0))
            )
            probabilities = logits.softmax(dim=1).numpy()
            for offset, entry in enumerate(batch_entries):
                picks = picks_from_probabilities(
                    probabilities[offset], rate, threshold
                )
                predictions["P"].append(picks["p"])
                predictions["S"].append(picks["s"])
                references["P"].append(entry.p_time)
                references["S"].append(entry.s_time)
            total_loss += float(loss) * len(batch_entries)
            windows += len(batch_entries)
            if collect_times is not None:
                collect_times.append(time.perf_counter() - started)
    scores = validation_scores(predictions, references, tolerances, mae_tolerance)
    return {
        "loss": total_loss / max(windows, 1),
        "scores": scores,
        "f1": combined_f1(scores),
        "windows": windows,
    }


def early_stop_value(validation: dict, metric: str) -> float:
    """Select the validation quantity used for early stopping."""
    scores = validation["scores"]
    if metric == "val_p_f1_0.2":
        return float(scores["P"]["at_0.2s"]["f1"])
    if metric == "val_p_f1_0.1":
        return float(scores["P"]["at_0.1s"]["f1"])
    if metric == "val_s_f1_0.2":
        return float(scores["S"]["at_0.2s"]["f1"])
    if metric == "val_loss":
        return -float(validation["loss"])
    return float(validation["f1"])


def curve_row(
    epoch: int,
    train_loss: float,
    validation: dict,
    seconds: float,
    is_best: bool,
    early_stop: float,
) -> dict:
    scores = validation["scores"]
    row = {
        "epoch": epoch,
        "train_loss": round(train_loss, 6),
        "val_loss": round(validation["loss"], 6),
        "val_p_f1_0.1": scores["P"]["at_0.1s"]["f1"],
        "val_p_f1_0.2": scores["P"]["at_0.2s"]["f1"],
        "val_p_mae": scores["P"]["mae"]["mae_s"],
        "val_s_f1_0.1": scores["S"]["at_0.1s"]["f1"],
        "val_s_f1_0.2": scores["S"]["at_0.2s"]["f1"],
        "val_s_mae": scores["S"]["mae"]["mae_s"],
        "val_f1_combined": round(validation["f1"], 6),
        "early_stop_value": round(float(early_stop), 6),
        "is_best": int(is_best),
        "epoch_seconds": round(seconds, 2),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return row


def write_curves(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path: Path, model, config: dict, epoch: int, row: dict, signature: str, label_stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": int(epoch),
            "val_f1": float(row["val_f1_combined"]),
            "early_stop_value": float(row["early_stop_value"]),
            "train_loss": float(row["train_loss"]),
            "val_loss": float(row["val_loss"]),
            "config": config,
            "split_signature": signature,
            "label_stats": label_stats,
            "seed": int(config["seed"]),
            "torch_version": torch.__version__,
        },
        path,
    )


def environment() -> dict:
    return {
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(config: dict):
    from seisbench.models import PhaseNet

    model = PhaseNet.from_pretrained(config.get("pretrained", "original"))
    model.to(config.get("device", "cpu"))
    return model


def experiment_guard(results_root: Path, run_name: str, max_experiments: int, overwrite: bool) -> None:
    if not run_name.startswith("exp"):
        return
    existing = sorted(
        path.name for path in results_root.glob("exp*") if path.is_dir()
    )
    target = results_root / run_name
    if target.exists() and not overwrite:
        raise SystemExit(
            f"run directory {target} already exists; pass --overwrite to replace it"
        )
    if not target.exists() and len(existing) >= max_experiments:
        raise SystemExit(
            f"experiment budget reached ({len(existing)}/{max_experiments}); "
            "ask before running another experiment (PRD §6 M3)"
        )


def measure(args, config, train_entries, val_entries, waveforms, scales, model, optimizer) -> int:
    generator = torch.Generator().manual_seed(int(config["seed"]))
    rng = np.random.default_rng(int(config["seed"]))
    train_times: list[float] = []
    val_times: list[float] = []
    started = time.perf_counter()
    loss, windows = train_epoch(
        model,
        train_entries,
        waveforms,
        scales,
        config,
        optimizer,
        generator,
        rng,
        max_steps=args.measure_steps,
        collect_times=train_times,
    )
    train_seconds = time.perf_counter() - started
    evaluate(
        model,
        val_entries[: max(args.measure_steps * int(config["batch_size"]), 1)],
        waveforms,
        scales,
        config,
        collect_times=val_times,
    )
    train_batch = float(np.mean(train_times)) if train_times else float("nan")
    val_batch = float(np.mean(val_times)) if val_times else float("nan")
    n_train_batches = math.ceil(len(train_entries) / int(config["batch_size"]))
    n_val_batches = math.ceil(len(val_entries) / int(config["batch_size"]))
    epoch_train_s = n_train_batches * train_batch
    epoch_val_s = n_val_batches * val_batch
    epoch_s = epoch_train_s + epoch_val_s
    overhead = 1.05
    epochs = int(args.epochs or config["epochs"])
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "measure",
        "environment": environment(),
        "windows": {"train": len(train_entries), "val": len(val_entries)},
        "batch_size": int(config["batch_size"]),
        "measured_batches": {
            "train": len(train_times),
            "val": len(val_times),
            "train_seconds_mean": round(train_batch, 4),
            "train_seconds_p95": round(float(np.percentile(train_times, 95)), 4) if train_times else None,
            "val_seconds_mean": round(val_batch, 4),
            "windows_per_second": round(int(config["batch_size"]) / train_batch, 2) if train_times else None,
        },
        "projection": {
            "train_batches_per_epoch": n_train_batches,
            "val_batches_per_epoch": n_val_batches,
            "minutes_per_epoch": round(epoch_s * overhead / 60.0, 2),
            "epochs": epochs,
            "total_minutes": round(epochs * epoch_s * overhead / 60.0, 1),
            "total_minutes_5_epochs": round(5 * epoch_s * overhead / 60.0, 1),
            "total_minutes_8_epochs": round(8 * epoch_s * overhead / 60.0, 1),
            "note": "includes data loading, augmentation, forward, backward, validation; 5% overhead for checkpoints/CSV",
        },
        "measured_loss_first_batches": round(loss, 4),
        "measured_windows_first_batches": windows,
        "measure_seconds": round(train_seconds, 2),
    }
    path = ROOT / "results" / "M3-benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(payload["projection"], indent=2))
    print("wrote", path)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run-name", default="exp1")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="write under cache/, do not count as an experiment")
    parser.add_argument("--max-steps", type=int, default=None, help="limit training batches per epoch (smoke)")
    parser.add_argument("--measure", action="store_true", help="time real batches and project the run")
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--no-headline", action="store_true", help="do not refresh results/M3-curves.csv")
    parser.add_argument(
        "--correction",
        action="store_true",
        help="bug-fix rerun (bypasses the 2-experiment guard; one *fix run allowed)",
    )
    parser.add_argument("--lr", type=float, default=None, help="override learning_rate (used for smoke probes)")
    parser.add_argument(
        "--freeze-bn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="freeze BatchNorm running statistics during training",
    )
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    config = load_config(ROOT / args.config)
    if args.lr is not None:
        config["learning_rate"] = float(args.lr)
    if args.freeze_bn is not None:
        config["freeze_batchnorm"] = bool(args.freeze_bn)
    seed = int(config["seed"])
    seed_everything(seed)
    torch.set_num_threads(int(config.get("torch_threads", 0) or torch.get_num_threads()))

    waveforms, scales, train_records = load_bucket(data_dir / "train.h5")
    _, _, gold_records = load_bucket(data_dir / "gold.h5")
    stored_order = str(config.get("component_order", "ZNE"))
    model_order = str(config.get("model_component_order", "ENZ"))
    waveforms = reorder_components(waveforms, stored_order, model_order)
    print(
        f"component order: stored {stored_order} -> model {model_order}",
        flush=True,
    )
    config["window_samples"] = int(waveforms.shape[-1])
    config["sampling_rate_hz"] = float(config.get("sampling_rate_hz", 100.0))
    duration = (config["window_samples"] - 1) / config["sampling_rate_hz"]

    split_config = config.get("split", {})
    gold_sets = list(split_config.get("eval_gold_sets", ["gold_PhaseNet"]))
    gold_events = gold_event_ids(gold_records, gold_sets)
    eligible = train_records
    if bool(split_config.get("exclude_gold_events", True)):
        eligible = exclude_events(train_records, gold_events)

    records_train, records_val = split_records_by_event(
        eligible,
        float(split_config.get("val_fraction", 0.15)),
        int(split_config.get("seed", seed)),
    )
    assert_disjoint(records_train, records_val)
    assert_no_excluded_events(records_train, gold_events)
    assert_no_excluded_events(records_val, gold_events)
    if not records_train or not records_val:
        raise SystemExit(
            f"empty split: train={len(records_train)} val={len(records_val)} records"
        )

    label_config = config.get("labels", {})
    position = {record["window_id"]: index for index, record in enumerate(train_records)}
    train_indices = [position[record["window_id"]] for record in records_train]
    val_indices = [position[record["window_id"]] for record in records_val]
    train_entries, train_label_stats = build_entries(
        records_train,
        label_config,
        config["sampling_rate_hz"],
        config["window_samples"],
        record_indices=train_indices,
    )
    val_entries, val_label_stats = build_entries(
        records_val,
        label_config,
        config["sampling_rate_hz"],
        config["window_samples"],
        record_indices=val_indices,
    )
    if not train_entries or not val_entries:
        raise SystemExit(
            f"empty label split: train={len(train_entries)} val={len(val_entries)} windows"
        )

    signature = split_signature(records_train, records_val)
    split_info = {
        **split_summary(records_train, records_val),
        "eligible_records": len(eligible),
        "excluded_gold_events": len(gold_events),
        "excluded_gold_sets": gold_sets,
        "train_windows_with_labels": len(train_entries),
        "val_windows_with_labels": len(val_entries),
        "label_stats_train": train_label_stats,
        "label_stats_val": val_label_stats,
    }
    print(
        f"split: train {len(train_entries)} win / {len(event_ids(records_train))} ev, "
        f"val {len(val_entries)} win / {len(event_ids(records_val))} ev; "
        f"gold {gold_sets} events excluded: {len(gold_events)}",
        flush=True,
    )
    print("labels train:", train_label_stats["label_sources"], flush=True)
    print("labels val:  ", val_label_stats["label_sources"], flush=True)
    print("dropped train:", train_label_stats["windows"], flush=True)

    model = make_model(config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    if args.measure:
        return measure(
            args, config, train_entries, val_entries, waveforms, scales, model, optimizer
        )

    if args.smoke:
        run_root = ROOT / "cache" / "m3_smoke" / args.run_name
        checkpoint_root = run_root / "checkpoints"
    else:
        results_root = ROOT / "results" / "M3"
        if args.correction:
            correction_runs = sorted(
                path.name for path in results_root.glob("*fix*") if path.is_dir()
            )
            if correction_runs:
                raise SystemExit(
                    f"a correction run already exists ({correction_runs}); "
                    "only one bug-fix rerun is allowed"
                )
            if (results_root / args.run_name).exists() and not args.overwrite:
                raise SystemExit(
                    f"run directory {results_root / args.run_name} already exists"
                )
        else:
            experiment_guard(
                results_root,
                args.run_name,
                int(config.get("max_experiments", 2)),
                args.overwrite,
            )
        run_root = results_root / args.run_name
        checkpoint_root = ROOT / "checkpoints" / "M3" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    resolved = dict(config)
    resolved["run"] = {
        "name": args.run_name,
        "seed": seed,
        "window_samples": config["window_samples"],
        "sampling_rate_hz": config["sampling_rate_hz"],
        "correction": bool(args.correction),
        "correction_reason": "ZNE/ENZ channel-order fix" if args.correction else None,
        "split": {key: value for key, value in split_info.items() if key not in ("train_event_ids", "val_event_ids")},
    }
    (run_root / "config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    (run_root / "split.json").write_text(
        json.dumps(split_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    epochs = int(args.epochs or config["epochs"])
    early_config = config.get("early_stopping", {})
    stopper = EarlyStopping(
        patience=int(early_config.get("patience", 2)),
        min_delta=float(early_config.get("min_delta", 0.0)),
    )
    rows: list[dict] = []
    curves_path = run_root / "curves.csv"
    headline_path = ROOT / "results" / "M3-curves.csv"
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    metadata = {
        "run": args.run_name,
        "correction": bool(args.correction),
        "correction_reason": "ZNE/ENZ channel-order fix" if args.correction else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": environment(),
        "seed": seed,
        "epochs_requested": epochs,
        "early_stopping": early_config,
        "split": {key: value for key, value in split_info.items() if key not in ("train_event_ids", "val_event_ids")},
        "label_stats_train": train_label_stats,
        "label_stats_val": val_label_stats,
        "checkpoint_dir": str(checkpoint_root),
    }
    started_at = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, windows = train_epoch(
            model,
            train_entries,
            waveforms,
            scales,
            config,
            optimizer,
            generator,
            rng,
            max_steps=args.max_steps,
        )
        validation = evaluate(
            model, val_entries, waveforms, scales, config
        )
        metric = str(early_config.get("metric", "val_f1_combined"))
        score = early_stop_value(validation, metric)
        is_best = stopper.update(score, epoch)
        seconds = time.perf_counter() - epoch_started
        row = curve_row(epoch, train_loss, validation, seconds, is_best, score)
        rows.append(row)
        write_curves(curves_path, rows)
        if not args.smoke and not args.no_headline:
            write_curves(headline_path, rows)
        save_checkpoint(
            checkpoint_root / f"epoch_{epoch:02d}.pt",
            model,
            config,
            epoch,
            row,
            signature,
            train_label_stats,
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_f1": row["val_f1_combined"],
                "config": config,
                "split_signature": signature,
            },
            checkpoint_root / "last.pt",
        )
        if is_best:
            save_checkpoint(
                checkpoint_root / "best.pt",
                model,
                config,
                epoch,
                row,
                signature,
                train_label_stats,
            )
        print(
            f"epoch {epoch}/{epochs} "
            f"train_loss={train_loss:.4f} val_loss={validation['loss']:.4f} "
            f"val P F1@0.2={row['val_p_f1_0.2']:.4f} "
            f"S F1@0.2={row['val_s_f1_0.2']:.4f} "
            f"combined={row['val_f1_combined']:.4f} "
            f"{'*' if is_best else ''} {seconds:.1f}s",
            flush=True,
        )
        if stopper.stopped:
            print(
                f"early stopping after {epoch} epochs "
                f"(best epoch {stopper.best_epoch}, "
                f"{metric}={stopper.best:.4f})",
                flush=True,
            )
            break
    total_seconds = time.perf_counter() - started_at
    metadata.update(
        {
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "epochs_run": len(rows),
            "best_epoch": stopper.best_epoch,
            "early_stopping_metric": str(early_config.get("metric", "val_f1_combined")),
            "best_early_stop_value": round(stopper.best, 6),
            "total_seconds": round(total_seconds, 1),
            "curves": str(curves_path),
            "best_checkpoint": str(checkpoint_root / "best.pt"),
        }
    )
    (run_root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"done: {len(rows)} epochs in {total_seconds / 60.0:.1f} min; "
        f"best epoch {stopper.best_epoch} "
        f"{early_config.get('metric', 'val_f1_combined')}={stopper.best:.4f}; "
        f"checkpoint {checkpoint_root / 'best.pt'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
