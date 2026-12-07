#!/usr/bin/env python
"""Expand automatic QC to every stored near-field primary window (M1 follow-up).

Targets only windows with ``qc_assessed=false``, distance <= 1.8 deg, and not
an S-centred secondary window. Uses the stored 30 s int16 waveform:
PhaseNet/GPD run on 30 s, EQTransformer on a symmetrically zero-padded 60 s
copy. Existing gold records are untouched. Writes new HDF5 buckets, manifest,
checksums, stats and reports atomically at the end.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import yaml
from obspy import Stream, Trace, UTCDateTime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from spicker.data.manifest import (  # noqa: E402
    MANIFEST_COLUMNS,
    _manifest_row,
    _write_dataset,
    sha256_file,
)
from spicker.qc.consensus import evaluate_consensus  # noqa: E402
from spicker.qc.picks import ModelEnsemble  # noqa: E402
from spicker.qc.report import StatsAccumulator, write_report  # noqa: E402


def load_dataset(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        waveforms = handle["waveforms"][:]
        ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in handle["window_ids"][()]
        ]
        scales = handle["scales"][:]
        records = [json.loads(value) for value in handle["records"][()]]
    return {
        "waveforms": waveforms,
        "ids": ids,
        "scales": scales,
        "records": records,
    }


def make_streams(record: dict, waveform: np.ndarray, scale: float):
    data = waveform.astype(np.float64) * float(scale)
    start = UTCDateTime(record["window_start_utc"])
    traces = []
    for row, channel in zip(data, ("BHZ", "BHN", "BHE")):
        trace = Trace(data=row.copy())
        trace.stats.channel = channel
        trace.stats.starttime = start
        trace.stats.sampling_rate = 100.0
        traces.append(trace)
    st30 = Stream(traces=traces)

    padded = np.pad(data, ((0, 0), (1500, 1500)))
    padded_traces = []
    for row, channel in zip(padded, ("BHZ", "BHN", "BHE")):
        trace = Trace(data=row.copy())
        trace.stats.channel = channel
        trace.stats.starttime = start - 15.0
        trace.stats.sampling_rate = 100.0
        padded_traces.append(trace)
    st60 = Stream(traces=padded_traces)
    return {
        "phasenet": st30,
        "gpd": st30,
        "eqtransformer": st60,
    }


def _round(value: float | None) -> float | str:
    return "" if value is None else round(float(value), 4)


def update_record(record: dict, picks: dict, consensus: dict) -> dict:
    updated = dict(record)
    updated["qc_assessed"] = True
    updated["bucket"] = consensus["bucket"]
    updated["ambiguous"] = bool(consensus["ambiguous"])
    updated["ambiguous_stored"] = bool(consensus["ambiguous"])
    updated["cross_model_pass"] = bool(consensus["cross_model_pass"])
    updated["catalog_assoc_pass"] = bool(consensus["catalog_assoc_pass"])
    updated["catalog_strict_pass"] = bool(consensus["catalog_strict_pass"])
    updated["pair_models"] = consensus["pair_models"]
    updated["pair_assoc_models"] = consensus["pair_assoc_models"]
    updated["lomo_phasenet"] = bool(consensus["lomo_phasenet"])
    updated["lomo_eqtransformer"] = bool(consensus["lomo_eqtransformer"])
    updated["lomo_gpd"] = bool(consensus["lomo_gpd"])
    updated["lomo_strict_phasenet"] = bool(consensus["lomo_strict_phasenet"])
    updated["lomo_strict_eqtransformer"] = bool(consensus["lomo_strict_eqtransformer"])
    updated["lomo_strict_gpd"] = bool(consensus["lomo_strict_gpd"])
    updated["gold_lomo_ready"] = bool(consensus["gold_lomo_ready"])
    updated["reasons"] = "|".join(consensus["reasons"])
    for model in ("phasenet", "eqtransformer", "gpd"):
        item = picks.get(model)
        updated[f"p_off_{model}"] = _round(item.p_offset if item else None)
        updated[f"s_off_{model}"] = _round(item.s_offset if item else None)
        updated[f"p_conf_{model}"] = _round(item.p_confidence if item else None)
        updated[f"s_conf_{model}"] = _round(item.s_confidence if item else None)
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--qc", default="configs/qc.yaml")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--limit", type=int, default=0, help="only assess N candidates (smoke test)"
    )
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    train_data = load_dataset(data_dir / "train.h5")
    gold_data = load_dataset(data_dir / "gold.h5")
    waveforms = {}
    scales = {}
    records = []
    for bundle in (train_data, gold_data):
        for identifier, waveform, scale, record in zip(
            bundle["ids"], bundle["waveforms"], bundle["scales"], bundle["records"]
        ):
            waveforms[identifier] = waveform
            scales[identifier] = float(scale)
            records.append(record)
    records_by_id = {record["window_id"]: record for record in records}
    if len(records_by_id) != len(records):
        raise SystemExit("duplicate window ids in train/gold")

    candidates = [
        record
        for record in records
        if not record.get("qc_assessed")
        and float(record.get("distance_deg") or 99) <= 1.8
        and "secondary_s_window" not in record.get("reasons", "")
    ]
    print(f"near-field primary unassessed candidates: {len(candidates):,}")

    updates_path = data_dir / "tmp" / "reqc_updates.json"
    updates_path.parent.mkdir(parents=True, exist_ok=True)
    if updates_path.exists():
        updates = json.loads(updates_path.read_text(encoding="utf-8"))
        print(f"resume: {len(updates):,} updated records already checkpointed")
    else:
        updates = {}

    data_config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    qc_config = yaml.safe_load((ROOT / args.qc).read_text(encoding="utf-8"))
    remaining = [record for record in candidates if record["window_id"] not in updates]
    ensemble = ModelEnsemble(qc_config)
    if remaining:
        ensemble.load()
        if ensemble.load_errors:
            print("model load errors:", ensemble.load_errors)
            return 1
    else:
        print("all candidates already assessed; skipping model load")

    started = time.perf_counter()
    done = 0
    for record in candidates:
        if args.limit and done >= args.limit:
            break
        if record["window_id"] in updates:
            continue
        identifier = record["window_id"]
        p_catalog = UTCDateTime(record["p_catalog_utc"])
        s_catalog = UTCDateTime(record["s_catalog_utc"])
        streams = make_streams(record, waveforms[identifier], scales[identifier])
        try:
            picks = ensemble.classify_models(streams, p_catalog, s_catalog)
        except Exception as exc:  # keep checkpointing; leave window unassessed
            print(f"  {identifier}: model error {type(exc).__name__}: {exc}")
            continue
        pick_dict = {key: value.as_dict() for key, value in picks.items()}
        consensus = evaluate_consensus(pick_dict, qc_config)
        updates[identifier] = update_record(record, picks, consensus)
        done += 1
        if done % args.save_every == 0:
            with open(updates_path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(updates, handle, ensure_ascii=False)
            gc.collect()
            elapsed = time.perf_counter() - started
            rate = done / elapsed if elapsed else 0
            print(
                f"  {done:,}/{len(candidates):,} assessed, "
                f"{rate:.2f} win/s, "
                f"elapsed {elapsed / 60:.1f} min"
            )
    with open(updates_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(updates, handle, ensure_ascii=False)
    if args.limit:
        print(f"--limit {args.limit}: checkpoint saved; dataset not rewritten.")
        return 0

    # Apply updates and rebuild buckets.
    for identifier, updated in updates.items():
        records_by_id[identifier] = updated
    final_records = list(records_by_id.values())
    train = [record for record in final_records if record["bucket"] == "train"]
    gold = [record for record in final_records if record["bucket"] == "gold"]
    ambiguous = [record for record in train if record.get("ambiguous")]
    print(
        f"new buckets: train={len(train):,}, gold={len(gold):,}, "
        f"ambiguous_flagged={len(ambiguous):,}"
    )
    if len(train) < 8000:
        print("ERROR: train count would fall below 8,000; dataset not rewritten.")
        return 1
    if len(ambiguous) > int(data_config["targets"]["ambiguous_max"]):
        print("WARNING: ambiguous flag count exceeds audit cap; storing all.")

    backup_dir = data_dir / "tmp" / "pre_reqc_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.h5", "gold.h5", "ambiguous.h5", "manifest.csv",
                 "checksums.sha256", "dataset_meta.json"):
        source = data_dir / name
        destination = backup_dir / name
        if source.exists() and not destination.exists():
            shutil.copy2(source, destination)
    print(f"backup of pre-reQC artifacts: {backup_dir}")

    def stack(records_subset: list[dict]) -> np.ndarray:
        if not records_subset:
            return np.zeros((0, 3, 3001), dtype=np.int16)
        return np.stack([waveforms[record["window_id"]] for record in records_subset])

    def ordered(records_subset: list[dict]) -> list[dict]:
        return sorted(records_subset, key=lambda item: item["window_id"])

    train = ordered(train)
    gold = ordered(gold)
    ambiguous = ordered(ambiguous)

    print("writing train.h5 / gold.h5 / ambiguous.h5 ...")
    _write_dataset(
        data_dir / "train.h5",
        stack(train),
        [record["window_id"] for record in train],
        [scales[record["window_id"]] for record in train],
        train,
        {"data": data_config, "qc": qc_config},
    )
    _write_dataset(
        data_dir / "gold.h5",
        stack(gold),
        [record["window_id"] for record in gold],
        [scales[record["window_id"]] for record in gold],
        gold,
        {"data": data_config, "qc": qc_config},
    )
    _write_dataset(
        data_dir / "ambiguous.h5",
        stack(ambiguous),
        [record["window_id"] for record in ambiguous],
        [scales[record["window_id"]] for record in ambiguous],
        ambiguous,
        {"data": data_config, "qc": qc_config},
    )

    all_records = ordered(train + gold)
    manifest_path = data_dir / "manifest.csv"
    import csv

    with open(manifest_path, "w", newline="\n", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in all_records:
            writer.writerow(_manifest_row(record))

    checksum_path = data_dir / "checksums.sha256"
    lines = []
    for name in ("train", "gold", "ambiguous"):
        path = data_dir / f"{name}.h5"
        lines.append(f"{sha256_file(path)}  {path.name}")
    lines.append(f"{sha256_file(manifest_path)}  manifest.csv")
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    def count(records_subset, predicate):
        return sum(1 for record in records_subset if predicate(record))

    counts = {
        "train": len(train),
        "gold": len(gold),
        "ambiguous_stored": len(ambiguous),
        "ambiguous_flagged": len(ambiguous),
        "gold_lomo_ready": count(gold, lambda record: record.get("gold_lomo_ready")),
        "lomo_gold_phasenet": count(gold, lambda record: record.get("lomo_phasenet")),
        "lomo_gold_eqtransformer": count(
            gold, lambda record: record.get("lomo_eqtransformer")
        ),
        "lomo_gold_gpd": count(gold, lambda record: record.get("lomo_gpd")),
        "gold_strict": count(gold, lambda record: record.get("catalog_strict_pass")),
        "qc_assessed": count(all_records, lambda record: record.get("qc_assessed")),
        "qc_unassessed": count(
            all_records, lambda record: not record.get("qc_assessed")
        ),
    }
    file_sizes = {
        name: (data_dir / f"{name}.h5").stat().st_size
        for name in ("train", "gold", "ambiguous")
    }
    file_sizes["manifest"] = manifest_path.stat().st_size
    meta_path = data_dir / "dataset_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["created_at"] = datetime.now(timezone.utc).isoformat()
    meta["counts"] = counts
    meta["file_sizes_bytes"] = file_sizes
    meta["data_bytes"] = sum(file_sizes.values())
    meta["checksums"] = {
        name: sha256_file(data_dir / f"{name}.h5")
        for name in ("train", "gold", "ambiguous")
    }
    meta["manifest_sha256"] = sha256_file(manifest_path)
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Update stats + reports.
    stats = StatsAccumulator.load(data_dir / "tmp" / "run_stats.json") or StatsAccumulator()
    stats.rebuild_from_records(all_records)
    stats.save(data_dir / "tmp" / "run_stats.json")
    write_report(
        stats,
        ROOT / "reports" / "qc_report.md",
        qc_config=qc_config,
        data_config=data_config,
        dataset_meta=meta,
        started_at=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        manifest_path=manifest_path,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_m1_report.py")],
        cwd=ROOT,
        check=False,
    )

    print("\nFINAL")
    print(json.dumps(counts, indent=2))
    print(f"data bytes: {meta['data_bytes']:,}")
    acceptance = {
        "train>=8000": counts["train"] >= 8000,
        "gold_lomo>=400": counts["gold_lomo_ready"] >= 400,
        "data<=1.2GB": meta["data_bytes"] <= 1.2 * 1024**3,
    }
    for key, ok in acceptance.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {key}")
    return 0 if all(acceptance.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
