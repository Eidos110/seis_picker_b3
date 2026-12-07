#!/usr/bin/env python
"""M1 dataset builder: FDSN → windows → auto-QC → gold/train/ambiguous.

Usage:
    python scripts/build_dataset.py --max-events 5 --data-dir data/smoke
    python scripts/build_dataset.py            # full M1 run
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SEISBENCH_CACHE_ROOT", str(ROOT / "cache" / "seisbench"))

from obspy.clients.fdsn import Client  # noqa: E402
from obspy.clients.fdsn.header import FDSNNoDataException  # noqa: E402
from obspy.taup import TauPyModel  # noqa: E402

from spicker.data.catalog import (  # noqa: E402
    build_queue,
    fetch_events,
    fetch_inventory,
    station_epochs,
    write_meta,
)
from spicker.data.extractor import download_event_stream, process_station  # noqa: E402
from spicker.data.manifest import merge_shards, read_shard, write_shard  # noqa: E402
from spicker.qc.picks import ModelEnsemble  # noqa: E402
from spicker.qc.report import StatsAccumulator, write_report  # noqa: E402


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dir_size(path: Path) -> int:
    return sum(
        file.stat().st_size
        for file in path.rglob("*")
        if file.is_file()
    )


def targets_met(stats: StatsAccumulator, targets: dict) -> bool:
    return (
        stats.buckets.get("train", 0) >= int(targets["train_windows"])
        and stats.gold_lomo_ready >= int(targets["gold_lomo_windows"])
    )


def progress_payload(
    stats: StatsAccumulator,
    queue_length: int,
    processed_events: int,
    elapsed: float,
    current: str,
) -> dict:
    rate = stats.windows_attempted / elapsed if elapsed > 0 else 0.0
    remaining_events = max(queue_length - processed_events, 0)
    eta = (
        elapsed / processed_events * remaining_events
        if processed_events > 0
        else None
    )
    return {
        "current_event": current,
        "processed_events": processed_events,
        "queue_length": queue_length,
        "windows_attempted": stats.windows_attempted,
        "physics_pass": stats.physics_pass,
        "buckets": dict(stats.buckets),
        "ambiguous_stored": stats.ambiguous_stored,
        "gold_lomo_ready": stats.gold_lomo_ready,
        "gold_strict": stats.gold_strict,
        "windows_per_second": round(rate, 3),
        "elapsed_seconds": round(elapsed, 1),
        "eta_seconds": round(eta, 1) if eta is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--qc", default="configs/qc.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--networks", default="", help="comma-separated subset, e.g. ZB")
    parser.add_argument("--target-train", type=int, default=0)
    parser.add_argument("--target-gold", type=int, default=0)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if data/dataset_meta.json already exists")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    data_config = load_yaml(ROOT / args.config)
    qc_config = load_yaml(ROOT / args.qc)
    targets = dict(data_config["targets"])
    if args.target_train:
        targets["train_windows"] = args.target_train
    if args.target_gold:
        targets["gold_windows"] = args.target_gold
        targets["gold_lomo_windows"] = args.target_gold

    data_dir = ROOT / args.data_dir
    meta_dir = data_dir / "meta"
    tmp_dir = data_dir / "tmp"
    shards_dir = tmp_dir / "shards"
    reports_dir = ROOT / args.reports_dir
    meta_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    print("=" * 78)
    print(" SeisPicker M1 — FDSN extraction + automatic QC")
    print(f" data dir: {data_dir}")
    print(f" targets: train={targets['train_windows']}, gold_lomo={targets['gold_lomo_windows']}, "
          f"ambiguous_max={targets['ambiguous_max']}")
    print("=" * 78)

    if (
        not args.force
        and not args.dry_run
        and (data_dir / "dataset_meta.json").exists()
        and not any(shards_dir.glob("*.h5"))
    ):
        print("\nDataset already built and temporary shards were cleaned up.")
        print("Skipping extraction. Use --force to rebuild from scratch.")
        meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
        print(f"  counts: {meta.get('counts')}")
        print(f"  data bytes: {meta.get('data_bytes', 0):,}")
        return 0

    print("\n[1/5] USGS catalog + FDSN station metadata")
    events = fetch_events(data_config, meta_dir)
    epochs_by_network = {}
    for network in data_config["networks"]:
        inventory = fetch_inventory(network, data_config, meta_dir)
        epochs = station_epochs(inventory, network, data_config)
        epochs_by_network[network] = epochs
        print(f"  {network}: {len(epochs)} station epochs, "
              f"{len({e.station for e in epochs})} stations")
    write_meta(meta_dir / "catalog_meta.json", events, epochs_by_network, data_config)
    print(f"  USGS events in region/period: {len(events):,}")

    queue = build_queue(events, epochs_by_network, data_config)
    if args.networks:
        allowed = {value.strip().upper() for value in args.networks.split(",") if value.strip()}
        queue = [item for item in queue if item["network"].upper() in allowed]
    if args.max_events:
        queue = queue[: args.max_events]
    print(f"  candidate event-network pairs: {len(queue):,} "
          f"(YS={sum(1 for item in queue if item['network'] == 'YS')}, "
          f"ZB={sum(1 for item in queue if item['network'] == 'ZB')})")
    if args.dry_run:
        for item in queue[:20]:
            print(
                f"  {item['event']['event_id']} {item['network']} "
                f"{item['event']['time'].isoformat()} "
                f"mag={item['event']['magnitude']} stations={len(item['stations'])}"
            )
        return 0

    print("\n[2/5] Loading the three pretrained models")
    ensemble = ModelEnsemble(qc_config)
    ensemble.load()
    if ensemble.load_errors:
        print("  model load errors:", ensemble.load_errors)
        return 1
    print("  loaded:", ", ".join(ensemble.models))
    taup = TauPyModel(model="iasp91")

    stats_path = tmp_dir / "run_stats.json"
    stats = StatsAccumulator.load(stats_path) or StatsAccumulator()
    if any(shards_dir.glob("*.h5")):
        print("  rebuilding record statistics from existing shards ...")
        stats.rebuild_from_shards(shards_dir)
        print(f"  rebuild: train={stats.buckets.get('train', 0)}, "
              f"gold={stats.buckets.get('gold', 0)}, "
              f"gold_lomo={stats.gold_lomo_ready}")
    progress_path = tmp_dir / "run_progress.json"
    existing_shards = {path.stem for path in shards_dir.glob("*.h5")}
    used_bytes = dir_size(data_dir)
    client = Client("IRIS", timeout=data_config["download"]["timeout_s"])
    max_ambiguous = int(targets["ambiguous_max"])
    sample_fraction = float(qc_config.get("coverage", {}).get("sample_fraction", 1.0))
    sample_modulus = 100
    sample_threshold = int(round(sample_fraction * sample_modulus))
    gold_max_distance = float(data_config["selection"]["gold_max_distance_deg"])
    candidate_index = stats.windows_attempted

    print("\n[3/5] Extraction")
    print(f"  resume: {len(existing_shards)} event shards already present; "
          f"{used_bytes / 1024**2:.1f} MiB used")
    extraction_started = time.perf_counter()
    processed_events = 0

    for item_index, item in enumerate(queue, start=1):
        if targets_met(stats, targets):
            break
        event = item["event"]
        network = item["network"]
        safe_event = "".join(
            char if char.isalnum() or char in "-_." else "_"
            for char in event["event_id"]
        )
        shard_path = shards_dir / f"{safe_event}_{network}.h5"
        if shard_path.exists():
            continue
        if used_bytes > float(data_config["disk"]["data_budget_gb"]) * 1024**3:
            print(f"  STOP: data budget reached ({used_bytes / 1024**3:.2f} GiB)")
            break
        free_gb = shutil.disk_usage(data_dir).free / 1024**3
        if free_gb < float(data_config["disk"]["min_free_gb"]):
            print(f"  STOP: disk guard (free {free_gb:.2f} GiB)")
            break

        processed_events += 1
        tag = f"{event['event_id']} {network} ({len(item['stations'])} st)"
        download_started = time.perf_counter()
        try:
            stream = download_event_stream(client, event, data_config, network)
        except FDSNNoDataException:
            stream = None
        except Exception as exc:
            stats.events_failed += 1
            print(f"  [{item_index}/{len(queue)}] {tag}: download failed "
                  f"({type(exc).__name__}: {exc})")
            continue
        download_done = time.perf_counter()
        stats.download_seconds += download_done - download_started
        if stream is None:
            stats.events_no_data += 1
            write_shard(shard_path, [], [], [], [])
            used_bytes = dir_size(data_dir)
            print(f"  [{item_index}/{len(queue)}] {tag}: no data")
            continue

        waveforms: list = []
        ids: list[str] = []
        scales: list[float] = []
        records: list[dict] = []
        station_errors = 0
        for station in item["stations"]:
            if targets_met(stats, targets):
                break
            assess = (
                station["distance_deg"] <= gold_max_distance
                and (candidate_index % sample_modulus) < sample_threshold
            )
            candidate_index += 1
            try:
                result = process_station(
                    event=event,
                    station=station,
                    stream=stream,
                    ensemble=ensemble,
                    taup=taup,
                    config=data_config,
                    qc_config=qc_config,
                    assess=assess,
                )
            except Exception as exc:  # keep the run alive; log for the agent report
                station_errors += 1
                stats.observe(
                    network=network,
                    station=station["station"],
                    magnitude=event["magnitude"],
                    depth=event["depth_km"],
                    distance=station["distance_deg"],
                    physics_reasons=["processing_error"],
                    record=None,
                    picks={},
                )
                print(f"    station {station['station']} processing error: "
                      f"{type(exc).__name__}: {exc}")
                continue

            record = result["record"]
            if record is not None and record.get("ambiguous"):
                if stats.ambiguous_stored >= max_ambiguous:
                    record["ambiguous_stored"] = False
            if record is not None and result.get("waveform") is not None:
                waveforms.append(result["waveform"])
                ids.append(record["window_id"])
                scales.append(float(result["scale"]))
                records.append(record)
            secondary = result.get("secondary")
            if secondary is not None:
                secondary_record = secondary["record"]
                waveforms.append(secondary["waveform"])
                ids.append(secondary_record["window_id"])
                scales.append(float(secondary["scale"]))
                records.append(secondary_record)
                stats.observe(
                    network=network,
                    station=station["station"],
                    magnitude=event["magnitude"],
                    depth=event["depth_km"],
                    distance=station["distance_deg"],
                    physics_reasons=[],
                    record=secondary_record,
                    picks={},
                )
            model_errors = {
                key: value.get("error")
                for key, value in result.get("picks", {}).items()
                if value.get("error")
            }
            stats.observe(
                network=network,
                station=station["station"],
                magnitude=event["magnitude"],
                depth=event["depth_km"],
                distance=station["distance_deg"],
                physics_reasons=result.get("physics_reasons", []),
                record=record,
                picks=result.get("picks", {}),
                model_errors=model_errors,
            )

        stats.events_processed += 1
        if waveforms:
            write_shard(shard_path, waveforms, ids, scales, records)
        else:
            write_shard(shard_path, [], [], [], [])
        del stream
        gc.collect()
        used_bytes = dir_size(data_dir)
        elapsed = time.perf_counter() - extraction_started
        progress = progress_payload(stats, len(queue), processed_events, elapsed, tag)
        progress["station_errors"] = station_errors
        progress_path.write_text(
            json.dumps(progress, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if processed_events % max(args.log_every, 1) == 0 or station_errors:
            print(
                f"  [{item_index}/{len(queue)}] {tag}: "
                f"attempt={stats.windows_attempted:,} "
                f"pass={stats.physics_pass:,} "
                f"gold={stats.buckets.get('gold', 0):,} "
                f"train={stats.buckets.get('train', 0):,} "
                f"amb={stats.ambiguous_stored:,} "
                f"| {progress['windows_per_second']:.2f} win/s "
                f"| {used_bytes / 1024**2:.0f} MiB"
            )
        if processed_events % 5 == 0:
            stats.save(stats_path)

    stats.save(stats_path)
    elapsed_total = time.perf_counter() - extraction_started
    print(
        f"\n  extraction stopped after {processed_events} new events, "
        f"{stats.events_processed} total, {elapsed_total:.1f}s"
    )
    print(
        f"  windows: attempted={stats.windows_attempted:,} "
        f"physics_pass={stats.physics_pass:,} "
        f"gold={stats.buckets.get('gold', 0):,} "
        f"train={stats.buckets.get('train', 0):,} "
        f"ambiguous={stats.ambiguous:,} gold_lomo_ready={stats.gold_lomo_ready:,}"
    )

    if args.no_merge:
        print("  --no-merge: shards left in", shards_dir)
        return 0

    print("\n[4/5] Merging shards → HDF5 + manifest.csv + checksums")
    merge_config = {"data": data_config, "qc": qc_config, "seed": data_config.get("seed", 42)}
    merge_result = merge_shards(shards_dir, data_dir, merge_config)
    meta = json.loads(
        (data_dir / "dataset_meta.json").read_text(encoding="utf-8")
    )
    print(f"  counts: {merge_result['counts']}")
    print(f"  data bytes: {meta['data_bytes']:,} "
          f"({meta['data_bytes'] / 1024**2:.1f} MiB)")
    print(f"  manifest: data/manifest.csv; checksums: data/checksums.sha256")

    print("\n[5/5] Agent adjudication → reports/qc_report.md")
    write_report(
        stats,
        reports_dir / "qc_report.md",
        qc_config=qc_config,
        data_config=data_config,
        dataset_meta=meta,
        started_at=started_at,
        manifest_path=data_dir / "manifest.csv",
    )
    print("  wrote reports/qc_report.md and reports/qc_by_station.csv")

    # Keep the shards until the user has inspected the run; they are the
    # recovery path for a merge/report bug. Data budget is checked on data/.
    acceptance = {
        "train_ok": merge_result["counts"]["train"] >= int(targets["train_windows"]),
        "gold_ok": merge_result["counts"]["gold_lomo_ready"]
        >= int(targets["gold_lomo_windows"]),
        "data_ok": meta["data_bytes"] <= float(data_config["disk"]["data_budget_gb"])
        * 1024**3,
        "manifest_ok": (data_dir / "manifest.csv").exists()
        and (data_dir / "checksums.sha256").exists(),
        "report_ok": (reports_dir / "qc_report.md").exists(),
    }
    print("\nACCEPTANCE")
    for key, value in acceptance.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    print(f"  counts: {merge_result['counts']}")
    return 0 if all(acceptance.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
