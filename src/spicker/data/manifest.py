"""HDF5 shards, dataset merge, manifest.csv and SHA-256 checksums."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

COMPONENT_ORDER = "ZNE"
WINDOW_SAMPLES = 3001
MANIFEST_COLUMNS = [
    "window_id",
    "bucket",
    "qc_assessed",
    "ambiguous",
    "network",
    "station",
    "event_id",
    "event_time",
    "event_latitude",
    "event_longitude",
    "event_depth_km",
    "magnitude",
    "distance_deg",
    "window_start_utc",
    "p_catalog_utc",
    "s_catalog_utc",
    "p_cat_offset_s",
    "s_cat_offset_s",
    "snr_db",
    "scale",
    "p_off_phasenet",
    "s_off_phasenet",
    "p_conf_phasenet",
    "s_conf_phasenet",
    "p_off_eqtransformer",
    "s_off_eqtransformer",
    "p_conf_eqtransformer",
    "s_conf_eqtransformer",
    "p_off_gpd",
    "s_off_gpd",
    "p_conf_gpd",
    "s_conf_gpd",
    "cross_model_pass",
    "catalog_assoc_pass",
    "catalog_strict_pass",
    "pair_models",
    "pair_assoc_models",
    "lomo_phasenet",
    "lomo_eqtransformer",
    "lomo_gpd",
    "gold_lomo_ready",
    "reasons",
    "waveform_sha256",
    "n_samples",
]


def window_id(
    event_id: str, network: str, station: str, window_start_utc: str
) -> str:
    stamp = window_start_utc.replace("-", "").replace(":", "").replace("T", "")
    return f"{event_id}_{network}_{station}_{stamp[:18]}"


def waveform_sha256(waveform: np.ndarray) -> str:
    array = np.ascontiguousarray(waveform, dtype="<i2")
    return hashlib.sha256(array.tobytes()).hexdigest()


def scale_to_int16(waveform: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale a float window into int16, returning (data, scale).

    ``waveform`` has shape (3, N). The stored scale is the multiplier that
    reconstructs the original counts: ``raw = int16 * scale``.
    """
    data = np.asarray(waveform, dtype=np.float64)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak <= 0:
        return np.zeros(data.shape, dtype=np.int16), 1.0
    scale = peak / 32000.0
    scaled = np.clip(np.rint(data / scale), -32768, 32767).astype(np.int16)
    return scaled, float(scale)


def write_shard(
    path: Path,
    waveforms: np.ndarray,
    ids: list[str],
    scales: list[float],
    records: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as handle:
        handle.attrs["created_at"] = datetime.now(timezone.utc).isoformat()
        handle.attrs["component_order"] = COMPONENT_ORDER
        handle.attrs["n_windows"] = len(ids)
        handle.attrs["status"] = "done"
        string_dtype = h5py.special_dtype(vlen=str)
        if len(ids):
            handle.create_dataset(
                "waveforms",
                data=np.asarray(waveforms, dtype=np.int16),
                chunks=(1, 3, WINDOW_SAMPLES),
                compression=None,
            )
            handle.create_dataset(
                "window_ids", data=np.asarray(ids, dtype=object), dtype=string_dtype
            )
            handle.create_dataset(
                "scales", data=np.asarray(scales, dtype=np.float32), dtype=np.float32
            )
            handle.create_dataset(
                "records",
                data=np.asarray(
                    [json.dumps(record, ensure_ascii=False) for record in records],
                    dtype=object,
                ),
                dtype=string_dtype,
            )
        else:
            handle.create_dataset(
                "waveforms", shape=(0, 3, WINDOW_SAMPLES), dtype=np.int16
            )
            handle.create_dataset("window_ids", shape=(0,), dtype=string_dtype)
            handle.create_dataset("scales", shape=(0,), dtype=np.float32)
            handle.create_dataset("records", shape=(0,), dtype=string_dtype)
    tmp.replace(path)


def read_shard(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        waveforms = handle["waveforms"][:]
        ids = [value for value in handle["window_ids"][()]]
        scales = handle["scales"][:]
        records = [
            json.loads(value.decode("utf-8") if isinstance(value, bytes) else value)
            for value in handle["records"][()]
        ]
    return {
        "waveforms": waveforms,
        "ids": ids,
        "scales": scales,
        "records": records,
        "n": int(waveforms.shape[0]),
    }


def _write_dataset(path: Path, waveforms: np.ndarray, ids: list[str], scales, records, config):
    with h5py.File(path, "w") as handle:
        handle.attrs["created_at"] = datetime.now(timezone.utc).isoformat()
        handle.attrs["component_order"] = COMPONENT_ORDER
        handle.attrs["sampling_rate_hz"] = 100
        handle.attrs["n_windows"] = len(ids)
        handle.attrs["config_json"] = json.dumps(config, sort_keys=True)
        string_dtype = h5py.special_dtype(vlen=str)
        if len(ids):
            handle.create_dataset(
                "waveforms",
                data=waveforms.astype(np.int16),
                chunks=(1, 3, WINDOW_SAMPLES),
                compression="lzf",
            )
            handle.create_dataset(
                "window_ids", data=np.asarray(ids, dtype=object), dtype=string_dtype
            )
            handle.create_dataset(
                "scales", data=np.asarray(scales, dtype=np.float32), dtype=np.float32
            )
            handle.create_dataset(
                "records",
                data=np.asarray(
                    [json.dumps(record, ensure_ascii=False) for record in records],
                    dtype=object,
                ),
                dtype=string_dtype,
            )
        else:
            handle.create_dataset(
                "waveforms", shape=(0, 3, WINDOW_SAMPLES), dtype=np.int16
            )
            handle.create_dataset("window_ids", shape=(0,), dtype=string_dtype)
            handle.create_dataset("scales", shape=(0,), dtype=np.float32)
            handle.create_dataset("records", shape=(0,), dtype=string_dtype)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge_shards(shards_dir: Path, data_dir: Path, config: dict) -> dict:
    """Merge per-event shards into train/gold/ambiguous HDF5 + manifest.csv."""
    data_dir.mkdir(parents=True, exist_ok=True)
    records_by_bucket: dict[str, list[dict]] = {"gold": [], "train": []}
    waveforms_by_bucket: dict[str, list[np.ndarray]] = {"gold": [], "train": []}
    scales_by_bucket: dict[str, list[float]] = {"gold": [], "train": []}
    ambiguous_records: list[dict] = []
    ambiguous_waveforms: list[np.ndarray] = []
    ambiguous_scales: list[float] = []

    shard_paths = sorted(
        path for path in shards_dir.glob("*.h5") if ".tmp." not in path.name
    )
    for shard_path in shard_paths:
        shard = read_shard(shard_path)
        for index, record in enumerate(shard["records"]):
            bucket = record["bucket"]
            if bucket not in records_by_bucket:
                raise ValueError(f"unknown bucket {bucket!r} in {shard_path}")
            waveform = shard["waveforms"][index]
            scale = float(shard["scales"][index])
            records_by_bucket[bucket].append(record)
            waveforms_by_bucket[bucket].append(waveform)
            scales_by_bucket[bucket].append(scale)
            if record.get("ambiguous") and record.get("ambiguous_stored"):
                ambiguous_records.append(record)
                ambiguous_waveforms.append(waveform)
                ambiguous_scales.append(scale)

    outputs = {}
    for bucket in ("train", "gold"):
        ids = [record["window_id"] for record in records_by_bucket[bucket]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate window ids in {bucket}")
        waveforms = (
            np.stack(waveforms_by_bucket[bucket])
            if waveforms_by_bucket[bucket]
            else np.zeros((0, 3, WINDOW_SAMPLES), dtype=np.int16)
        )
        path = data_dir / f"{bucket}.h5"
        _write_dataset(
            path,
            waveforms,
            ids,
            scales_by_bucket[bucket],
            records_by_bucket[bucket],
            config,
        )
        outputs[bucket] = {
            "path": path,
            "n": len(ids),
        }

    ambiguous_waveforms_array = (
        np.stack(ambiguous_waveforms)
        if ambiguous_waveforms
        else np.zeros((0, 3, WINDOW_SAMPLES), dtype=np.int16)
    )
    ambiguous_path = data_dir / "ambiguous.h5"
    _write_dataset(
        ambiguous_path,
        ambiguous_waveforms_array,
        [record["window_id"] for record in ambiguous_records],
        ambiguous_scales,
        ambiguous_records,
        config,
    )
    outputs["ambiguous"] = {"path": ambiguous_path, "n": len(ambiguous_records)}

    all_records = sorted(
        records_by_bucket["train"] + records_by_bucket["gold"],
        key=lambda item: item["window_id"],
    )
    manifest_path = data_dir / "manifest.csv"
    with open(manifest_path, "w", newline="\n", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in all_records:
            writer.writerow(_manifest_row(record))

    checksum_path = data_dir / "checksums.sha256"
    lines = []
    for key in ("train", "gold", "ambiguous"):
        path = outputs[key]["path"]
        lines.append(f"{sha256_file(path)}  {path.name}")
    lines.append(f"{sha256_file(manifest_path)}  {manifest_path.name}")
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    counts = {
        "train": outputs["train"]["n"],
        "gold": outputs["gold"]["n"],
        "ambiguous_stored": outputs["ambiguous"]["n"],
        "ambiguous_flagged": sum(
            1 for record in all_records if record.get("ambiguous")
        ),
        "gold_lomo_ready": sum(
            1 for record in records_by_bucket["gold"] if record.get("gold_lomo_ready")
        ),
        "lomo_gold_phasenet": sum(
            1 for record in records_by_bucket["gold"] if record.get("lomo_phasenet")
        ),
        "lomo_gold_eqtransformer": sum(
            1
            for record in records_by_bucket["gold"]
            if record.get("lomo_eqtransformer")
        ),
        "lomo_gold_gpd": sum(
            1 for record in records_by_bucket["gold"] if record.get("lomo_gpd")
        ),
        "gold_strict": sum(
            1
            for record in records_by_bucket["gold"]
            if record.get("catalog_strict_pass")
        ),
        "qc_assessed": sum(1 for record in all_records if record.get("qc_assessed")),
        "qc_unassessed": sum(
            1 for record in all_records if not record.get("qc_assessed")
        ),
    }
    file_sizes = {
        key: outputs[key]["path"].stat().st_size for key in ("train", "gold", "ambiguous")
    }
    file_sizes["manifest"] = manifest_path.stat().st_size
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "file_sizes_bytes": file_sizes,
        "data_bytes": sum(file_sizes.values()),
        "component_order": COMPONENT_ORDER,
        "sampling_rate_hz": 100,
        "window_samples": WINDOW_SAMPLES,
        "checksums": {
            key: sha256_file(outputs[key]["path"]) for key in ("train", "gold", "ambiguous")
        },
        "manifest_sha256": sha256_file(manifest_path),
        "config": config,
        "shards": len(shard_paths),
    }
    meta_path = data_dir / "dataset_meta.json"
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {"counts": counts, "file_sizes": file_sizes, "meta_path": meta_path}


def _manifest_row(record: dict) -> dict:
    row = {key: record.get(key, "") for key in MANIFEST_COLUMNS}
    for key, value in list(row.items()):
        if isinstance(value, float):
            row[key] = round(value, 4)
        elif isinstance(value, (list, tuple)):
            row[key] = "|".join(str(item) for item in value)
        elif value is None:
            row[key] = ""
    return row
