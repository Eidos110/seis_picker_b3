"""Manifest, checksum and HDF5 round-trip tests."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from spicker.data.manifest import (
    MANIFEST_COLUMNS,
    merge_shards,
    read_shard,
    scale_to_int16,
    sha256_file,
    waveform_sha256,
    window_id,
    write_shard,
)


def make_record(identifier: str, bucket: str, ambiguous: bool) -> dict:
    return {
        "window_id": identifier,
        "bucket": bucket,
        "qc_assessed": not ambiguous,
        "ambiguous": ambiguous,
        "ambiguous_stored": ambiguous,
        "network": "YS",
        "station": "TEST",
        "event_id": "ev1",
        "event_time": "2020-01-01T00:00:00.000000Z",
        "event_latitude": -8.0,
        "event_longitude": 120.0,
        "event_depth_km": 10.0,
        "magnitude": 4.5,
        "distance_deg": 0.5,
        "window_start_utc": "2020-01-01T00:00:20.000000Z",
        "p_catalog_utc": "2020-01-01T00:00:25.000000Z",
        "s_catalog_utc": "2020-01-01T00:00:40.000000Z",
        "p_cat_offset_s": 5.0,
        "s_cat_offset_s": 20.0,
        "snr_db": 10.0,
        "scale": 1.0,
        "p_off_phasenet": 0.1,
        "s_off_phasenet": 0.1,
        "p_conf_phasenet": 0.9,
        "s_conf_phasenet": 0.8,
        "p_off_eqtransformer": 0.1,
        "s_off_eqtransformer": 0.1,
        "p_conf_eqtransformer": 0.9,
        "s_conf_eqtransformer": 0.8,
        "p_off_gpd": 0.1,
        "s_off_gpd": 0.1,
        "p_conf_gpd": 0.9,
        "s_conf_gpd": 0.8,
        "cross_model_pass": True,
        "catalog_assoc_pass": True,
        "catalog_strict_pass": True,
        "pair_models": "phasenet+eqtransformer",
        "pair_assoc_models": "phasenet+eqtransformer",
        "lomo_phasenet": False,
        "lomo_eqtransformer": False,
        "lomo_gpd": True,
        "gold_lomo_ready": bucket == "gold",
        "reasons": "",
        "waveform_sha256": "0" * 64,
        "n_samples": 3001,
    }


def test_scale_to_int16_roundtrip():
    rng = np.random.default_rng(3)
    waveform = rng.normal(0, 5000, (3, 3001))
    scaled, scale = scale_to_int16(waveform)
    assert scaled.dtype == np.int16
    assert np.abs(scaled).max() <= 32767
    restored = scaled.astype(np.float64) * scale
    assert np.allclose(restored, waveform, atol=1.0)


def test_waveform_sha256_is_deterministic_and_sensitive():
    rng = np.random.default_rng(4)
    waveform = rng.integers(-1000, 1000, (3, 3001), dtype=np.int16)
    first = waveform_sha256(waveform)
    assert first == waveform_sha256(waveform.copy())
    assert len(first) == 64
    changed = waveform.copy()
    changed[0, 0] += 1
    assert first != waveform_sha256(changed)


def test_window_id_contains_event_network_station_and_is_unique():
    first = window_id("us123", "YS", "TL02", "2020-01-01T00:00:20.000000Z")
    second = window_id("us123", "YS", "TL02", "2020-01-01T00:00:21.000000Z")
    assert first != second
    assert first.startswith("us123_YS_TL02_")
    assert "2020" in first


def test_empty_shard_roundtrip(tmp_path):
    shard = tmp_path / "empty.h5"
    write_shard(shard, [], [], [], [])
    loaded = read_shard(shard)
    assert loaded["n"] == 0
    assert loaded["ids"] == []
    assert loaded["records"] == []


def test_merge_shards_writes_manifest_checksums_and_buckets(tmp_path):
    shards = tmp_path / "shards"
    data = tmp_path / "data"
    rng = np.random.default_rng(5)
    waveforms = rng.integers(-1000, 1000, (2, 3, 3001), dtype=np.int16)
    records = [
        make_record("train_window", "train", ambiguous=True),
        make_record("gold_window", "gold", ambiguous=False),
    ]
    write_shard(
        shards / "ev1_YS.h5",
        waveforms,
        [record["window_id"] for record in records],
        [0.5, 0.5],
        records,
    )
    result = merge_shards(shards, data, {"test": True})
    assert result["counts"]["train"] == 1
    assert result["counts"]["gold"] == 1
    assert result["counts"]["ambiguous_stored"] == 1
    assert result["counts"]["gold_lomo_ready"] == 1
    assert result["counts"]["gold_strict"] == 1
    assert result["counts"]["qc_assessed"] == 1
    assert result["counts"]["qc_unassessed"] == 1

    with open(data / "manifest.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert set(rows[0]) == set(MANIFEST_COLUMNS)
    assert {row["window_id"] for row in rows} == {"train_window", "gold_window"}

    checksums = (data / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert len(checksums) == 4
    assert sha256_file(data / "train.h5") in checksums[0]
    assert sha256_file(data / "manifest.csv") in checksums[-1]

    with h5py.File(data / "train.h5", "r") as handle:
        assert handle["waveforms"].shape == (1, 3, 3001)
        assert handle.attrs["component_order"] == "ZNE"
    with h5py.File(data / "ambiguous.h5", "r") as handle:
        assert handle["waveforms"].shape == (1, 3, 3001)

    meta = json.loads((data / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta["data_bytes"] > 0
    assert meta["counts"]["gold"] == 1
