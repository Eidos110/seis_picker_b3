"""Agent adjudication layer: aggregate QC statistics and write reports/qc_report.md."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def percentile(values: list[float], q: float) -> float | None:
    clean = [value for value in values if value is not None and not math.isnan(value)]
    if not clean:
        return None
    return float(np.percentile(np.asarray(clean, dtype=np.float64), q))


def mag_bin(magnitude: float) -> str:
    if magnitude < 4.5:
        return "<4.5"
    if magnitude < 5.0:
        return "4.5-5.0"
    if magnitude < 5.5:
        return "5.0-5.5"
    return ">=5.5"


def depth_bin(depth: float) -> str:
    if depth < 30:
        return "<30 km"
    if depth < 70:
        return "30-70 km"
    if depth < 150:
        return "70-150 km"
    return ">=150 km"


def distance_bin(distance: float) -> str:
    if distance < 0.5:
        return "<0.5 deg"
    if distance < 1.0:
        return "0.5-1.0 deg"
    if distance < 1.5:
        return "1.0-1.5 deg"
    if distance < 1.8:
        return "1.5-1.8 deg"
    if distance < 2.5:
        return "1.8-2.5 deg"
    return ">=2.5 deg"


class StatsAccumulator:
    def __init__(self) -> None:
        self.events_processed = 0
        self.events_failed = 0
        self.events_no_data = 0
        self.windows_attempted = 0
        self.physics_pass = 0
        self.physics_fail_reasons: Counter = Counter()
        self.buckets: Counter = Counter()
        self.ambiguous = 0
        self.ambiguous_stored = 0
        self.gold_strict = 0
        self.gold_lomo_ready = 0
        self.qc_assessed = 0
        self.qc_unassessed = 0
        self.download_seconds = 0.0
        self.model_errors: Counter = Counter()
        self.model_missing: Counter = Counter()
        self.model_present: Counter = Counter()
        self.residuals: dict[str, list[float]] = defaultdict(list)
        self.cross_p_diff: list[float] = []
        self.cross_s_diff: list[float] = []
        self.pair_models: Counter = Counter()
        self.by_network: dict[str, dict] = defaultdict(self._empty_bucket)
        self.by_station: dict[str, dict] = defaultdict(self._empty_bucket)
        self.by_magnitude: dict[str, dict] = defaultdict(self._empty_bucket)
        self.by_depth: dict[str, dict] = defaultdict(self._empty_bucket)
        self.by_distance: dict[str, dict] = defaultdict(self._empty_bucket)

    @staticmethod
    def _empty_bucket() -> dict:
        return {
            "attempted": 0,
            "physics_pass": 0,
            "gold": 0,
            "ambiguous": 0,
            "physics_fail": 0,
        }

    def observe(
        self,
        *,
        network: str,
        station: str,
        magnitude: float,
        depth: float,
        distance: float,
        physics_reasons: list[str],
        record: dict | None,
        picks: dict,
        model_errors: dict | None = None,
    ) -> None:
        self.windows_attempted += 1
        bins = {
            "network": (network, self.by_network),
            "station": (station, self.by_station),
            "magnitude": (mag_bin(magnitude), self.by_magnitude),
            "depth": (depth_bin(depth), self.by_depth),
            "distance": (distance_bin(distance), self.by_distance),
        }
        for _, (key, mapping) in bins.items():
            mapping[key]["attempted"] += 1

        if record is None:
            self.physics_fail_reasons.update(physics_reasons or ["unknown"])
            for _, (key, mapping) in bins.items():
                mapping[key]["physics_fail"] += 1
            for key, item in picks.items():
                for phase in ("p", "s"):
                    if item.get(f"{phase}_offset") is None:
                        self.model_missing[f"{key}_{phase}"] += 1
                    else:
                        self.model_present[f"{key}_{phase}"] += 1
                        self.residuals[f"{key}_{phase}"].append(
                            float(item[f"{phase}_offset"])
                        )
            if model_errors:
                for key, error in model_errors.items():
                    self.model_errors[f"{key}: {error}"] += 1
            return

        self.physics_pass += 1
        self.buckets[record["bucket"]] += 1
        if record.get("qc_assessed"):
            self.qc_assessed += 1
        else:
            self.qc_unassessed += 1
        if record.get("ambiguous"):
            self.ambiguous += 1
            if record.get("ambiguous_stored"):
                self.ambiguous_stored += 1
        if record.get("catalog_strict_pass"):
            self.gold_strict += 1
        if record.get("gold_lomo_ready"):
            self.gold_lomo_ready += 1
        if record.get("pair_models"):
            self.pair_models[record["pair_models"]] += 1
        for name, value in (
            ("cross_p_diff", record.get("min_p_diff")),
            ("cross_s_diff", record.get("min_s_diff")),
        ):
            if value is not None:
                getattr(self, name).append(float(value))
        for _, (key, mapping) in bins.items():
            mapping[key]["physics_pass"] += 1
            mapping[key]["gold"] += int(record["bucket"] == "gold")
            mapping[key]["ambiguous"] += int(bool(record.get("ambiguous")))

        for key, item in picks.items():
            for phase in ("p", "s"):
                if item.get(f"{phase}_offset") is None:
                    self.model_missing[f"{key}_{phase}"] += 1
                else:
                    self.model_present[f"{key}_{phase}"] += 1
                    self.residuals[f"{key}_{phase}"].append(
                        float(item[f"{phase}_offset"])
                    )

    # ------------------------------------------------------------------ #
    # Persistence (used for progress monitoring and report generation)
    # ------------------------------------------------------------------ #
    def to_dict(self, include_raw: bool = False) -> dict:
        def summarize(values: list[float]) -> dict:
            return {
                "n": len(values),
                "p50": percentile(values, 50),
                "p90": percentile(values, 90),
                "p95": percentile(values, 95),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "events_processed": self.events_processed,
            "events_failed": self.events_failed,
            "events_no_data": self.events_no_data,
            "windows_attempted": self.windows_attempted,
            "physics_pass": self.physics_pass,
            "physics_fail_reasons": dict(self.physics_fail_reasons),
            "buckets": dict(self.buckets),
            "ambiguous": self.ambiguous,
            "ambiguous_stored": self.ambiguous_stored,
            "gold_strict": self.gold_strict,
            "gold_lomo_ready": self.gold_lomo_ready,
            "qc_assessed": self.qc_assessed,
            "qc_unassessed": self.qc_unassessed,
            "download_seconds": round(self.download_seconds, 2),
            "model_errors": dict(self.model_errors),
            "model_missing": dict(self.model_missing),
            "model_present": dict(self.model_present),
            "pair_models": dict(self.pair_models),
            "residual_summary": {
                key: summarize(values) for key, values in self.residuals.items()
            },
            "cross_p_diff": summarize(self.cross_p_diff),
            "cross_s_diff": summarize(self.cross_s_diff),
            "by_network": dict(self.by_network),
            "by_station": dict(self.by_station),
            "by_magnitude": dict(self.by_magnitude),
            "by_depth": dict(self.by_depth),
            "by_distance": dict(self.by_distance),
        }
        if include_raw:
            payload["_raw"] = {
                "residuals": {key: list(values) for key, values in self.residuals.items()},
                "cross_p_diff": list(self.cross_p_diff),
                "cross_s_diff": list(self.cross_s_diff),
            }
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "StatsAccumulator":
        stats = cls()
        stats.events_processed = int(payload.get("events_processed", 0))
        stats.events_failed = int(payload.get("events_failed", 0))
        stats.events_no_data = int(payload.get("events_no_data", 0))
        stats.windows_attempted = int(payload.get("windows_attempted", 0))
        stats.physics_pass = int(payload.get("physics_pass", 0))
        stats.physics_fail_reasons = Counter(payload.get("physics_fail_reasons", {}))
        stats.buckets = Counter(payload.get("buckets", {}))
        stats.ambiguous = int(payload.get("ambiguous", 0))
        stats.ambiguous_stored = int(payload.get("ambiguous_stored", 0))
        stats.gold_strict = int(payload.get("gold_strict", 0))
        stats.gold_lomo_ready = int(payload.get("gold_lomo_ready", 0))
        stats.qc_assessed = int(payload.get("qc_assessed", 0))
        stats.qc_unassessed = int(payload.get("qc_unassessed", 0))
        stats.download_seconds = float(payload.get("download_seconds", 0.0))
        stats.model_errors = Counter(payload.get("model_errors", {}))
        stats.model_missing = Counter(payload.get("model_missing", {}))
        stats.model_present = Counter(payload.get("model_present", {}))
        stats.pair_models = Counter(payload.get("pair_models", {}))
        raw = payload.get("_raw", {})
        stats.residuals = defaultdict(list)
        for key, values in raw.get("residuals", {}).items():
            stats.residuals[key] = list(values)
        stats.cross_p_diff = list(raw.get("cross_p_diff", []))
        stats.cross_s_diff = list(raw.get("cross_s_diff", []))
        stats.by_network = defaultdict(cls._empty_bucket, payload.get("by_network", {}))
        stats.by_station = defaultdict(cls._empty_bucket, payload.get("by_station", {}))
        stats.by_magnitude = defaultdict(cls._empty_bucket, payload.get("by_magnitude", {}))
        stats.by_depth = defaultdict(cls._empty_bucket, payload.get("by_depth", {}))
        stats.by_distance = defaultdict(cls._empty_bucket, payload.get("by_distance", {}))
        return stats

    def save(self, path: Path, include_raw: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(include_raw=include_raw), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def rebuild_from_shards(self, shards_dir: Path) -> None:
        """Rebuild record-derived statistics from committed shards."""
        from spicker.data.manifest import read_shard

        records = []
        paths = sorted(
            path for path in shards_dir.glob("*.h5") if ".tmp." not in path.name
        )
        for path in paths:
            records.extend(read_shard(path)["records"])
        self.rebuild_from_records(records)

    def rebuild_from_records(self, records: list[dict]) -> None:
        """Rebuild record-derived statistics, preserving failure counters."""
        old_fail = Counter(self.physics_fail_reasons)
        old_failed = self.events_failed
        old_no_data = self.events_no_data
        old_download = self.download_seconds
        events: set[str] = set()

        self.__init__()  # reset record-derived counters and bins
        for record in records:
            self._observe_record(record)
            events.add(str(record.get("event_id")))
        self.events_processed = len(events)
        self.events_failed = old_failed
        self.events_no_data = old_no_data
        self.download_seconds = old_download
        self.physics_fail_reasons = old_fail
        self.windows_attempted = self.physics_pass + sum(old_fail.values())

    def _observe_record(self, record: dict) -> None:
        def _pick_value(key: str) -> float | None:
            value = record.get(key)
            if value is None or value == "":
                return None
            return float(value)

        picks = {
            key: {
                "p_offset": _pick_value(f"p_off_{key}"),
                "s_offset": _pick_value(f"s_off_{key}"),
                "p_confidence": _pick_value(f"p_conf_{key}"),
                "s_confidence": _pick_value(f"s_conf_{key}"),
            }
            for key in ("phasenet", "eqtransformer", "gpd")
        }
        self.observe(
            network=record.get("network", "?"),
            station=record.get("station", "?"),
            magnitude=float(record.get("magnitude") or 0.0),
            depth=float(record.get("event_depth_km") or 0.0),
            distance=float(record.get("distance_deg") or 0.0),
            physics_reasons=[],
            record=record,
            picks=picks,
        )

    @classmethod
    def load(cls, path: Path) -> "StatsAccumulator | None":
        if not path.exists():
            return None
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            return None


def _rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "—"
    return f"{100.0 * numerator / denominator:.1f}%"


def write_report(
    stats: StatsAccumulator,
    output_path: Path,
    *,
    qc_config: dict,
    data_config: dict,
    dataset_meta: dict | None,
    started_at: str,
    manifest_path: Path | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = stats.to_dict()
    manifest_rows: list[dict] = []
    if manifest_path is not None and manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as handle:
            manifest_rows = list(csv.DictReader(handle))
    cross_p = _cross_diffs(manifest_rows, "p") if manifest_rows else stats.cross_p_diff
    cross_s = _cross_diffs(manifest_rows, "s") if manifest_rows else stats.cross_s_diff
    meta_counts = (dataset_meta or {}).get("counts", {})
    attempted = max(stats.windows_attempted, int(meta_counts.get("train", 0)) + int(meta_counts.get("gold", 0)))
    passed = int(meta_counts.get("train", 0)) + int(meta_counts.get("gold", 0))
    if passed == 0:
        passed = stats.physics_pass
    gold = int(meta_counts.get("gold", stats.buckets.get("gold", 0)))
    train = int(meta_counts.get("train", stats.buckets.get("train", 0)))
    ambiguous_count = int(meta_counts.get("ambiguous_flagged", stats.ambiguous))
    qc_assessed = int(meta_counts.get("qc_assessed", stats.qc_assessed))
    qc_unassessed = int(meta_counts.get("qc_unassessed", stats.qc_unassessed))
    gold_lomo = int(meta_counts.get("gold_lomo_ready", stats.gold_lomo_ready))
    gold_strict = int(meta_counts.get("gold_strict", stats.gold_strict))

    lines: list[str] = []
    lines.append("# QC Report — Auto-Adjudication (M1)")
    lines.append("")
    lines.append("_Auto-generated by `scripts/build_dataset.py`. No manual QC._")
    lines.append("")
    lines.append(f"- Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- QC/report run started: {started_at}")
    lines.append(f"- Events represented (stored windows): **{stats.events_processed}** "
                 f"(failed {stats.events_failed}, no-data {stats.events_no_data})")
    lines.append(f"- Windows attempted: **{attempted:,}**; physics pass: "
                 f"**{passed:,}** ({_rate(passed, attempted)})")
    lines.append(f"- Full 3-model QC coverage: **{qc_assessed:,}** windows "
                 f"({_rate(qc_assessed, passed)} of physics pass); "
                 f"weak-label train without gold QC: **{qc_unassessed:,}**")
    lines.append("")

    lines.append("## Bucket distribution")
    lines.append("")
    lines.append("| Bucket | Windows | Share of physics-pass |")
    lines.append("|---|---:|---:|")
    lines.append(f"| gold (LOMO-ready {gold_lomo:,}) | {gold:,} | "
                 f"{_rate(gold, passed)} |")
    lines.append(f"| train (weak label) | {train:,} | {_rate(train, passed)} |")
    lines.append(f"| ambiguous (subset of train) | {ambiguous_count:,} | "
                 f"{_rate(ambiguous_count, passed)} |")
    lines.append("")
    if gold:
        lines.append("Gold-set LOMO breakdown (windows where the other two models "
                     "agree on P and S):")
        lines.append("")
        lines.append("| Excluded model (evaluated model) | Gold windows |")
        lines.append("|---|---:|")
        for key, label in (
            ("lomo_gold_phasenet", "PhaseNet"),
            ("lomo_gold_eqtransformer", "EQTransformer"),
            ("lomo_gold_gpd", "GPD"),
        ):
            lines.append(f"| {label} | {int(meta_counts.get(key, 0)):,} |")
        lines.append("")
    lines.append(
        "Ambiguous windows are **not silently discarded**: they remain in the "
        "weak-label train pool, are flagged (`ambiguous=true`), and an audit "
        "copy is stored in `data/ambiguous.h5`. They are excluded from the "
        "headline gold metrics."
    )
    lines.append("")

    lines.append("## Physics gates (lapis 1)")
    lines.append("")
    lines.append("| Reason | Count |")
    lines.append("|---|---:|")
    if stats.physics_fail_reasons:
        for reason, count in stats.physics_fail_reasons.most_common():
            lines.append(f"| {reason} | {count:,} |")
    else:
        lines.append("| — | 0 |")
    lines.append("")

    lines.append("## Consensus (lapis 2)")
    lines.append("")
    lines.append("| Rule | Value |")
    lines.append("|---|---|")
    lines.append(f"| Cross-model tolerance | ±{qc_config['consensus']['cross_model_tolerance_s']} s |")
    lines.append(f"| PRD strict catalog tolerance | ±{qc_config['consensus']['catalog_tolerance_s']} s |")
    lines.append(f"| Catalog association tolerance used for gold | "
                 f"±{qc_config['consensus']['catalog_association_tolerance_s']} s |")
    lines.append(f"| Gold windows passing the strict PRD gate | **{gold_strict:,}** |")
    lines.append(f"| Gold windows LOMO-ready | **{gold_lomo:,}** |")
    lines.append("")
    lines.append("Cross-model P/S differences (all pairs with two picks):")
    lines.append("")
    lines.append("| Phase | n | p50 | p90 | p95 | max |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, values in (("P", cross_p), ("S", cross_s)):
        lines.append(
            f"| {key} | {len(values):,} | {percentile(values, 50) or 0:.3f} | "
            f"{percentile(values, 90) or 0:.3f} | {percentile(values, 95) or 0:.3f} | "
            f"{max(values) if values else 0:.3f} |"
        )
    lines.append("")
    lines.append("Catalog residuals by model (pick minus TauP arrival, seconds):")
    lines.append("")
    lines.append("| Model/phase | n | p50 | p90 | p95 | min | max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key in sorted(stats.residuals):
        values = stats.residuals[key]
        lines.append(
            f"| {key} | {len(values):,} | {percentile(values, 50) or 0:.2f} | "
            f"{percentile(values, 90) or 0:.2f} | {percentile(values, 95) or 0:.2f} | "
            f"{min(values) if values else 0:.2f} | {max(values) if values else 0:.2f} |"
        )
    lines.append("")
    lines.append("Per-model pick availability (full-QC assessed windows):")
    lines.append("")
    lines.append("| Model/phase | Present | Missing |")
    lines.append("|---|---:|---:|")
    assessed_rows = [
        row for row in manifest_rows if row.get("qc_assessed") == "True"
    ] if manifest_rows else []
    for key in sorted(set(stats.model_present) | set(stats.model_missing)):
        if assessed_rows:
            model, phase = key.rsplit("_", 1)
            present = sum(
                1
                for row in assessed_rows
                if row.get(f"{phase}_off_{model}", "") != ""
            )
            missing = len(assessed_rows) - present
        else:
            present = stats.model_present.get(key, 0)
            missing = stats.model_missing.get(key, 0)
        lines.append(f"| {key} | {present:,} | {missing:,} |")
    lines.append("")

    lines.append("## Distribution")
    lines.append("")
    distance_note = False
    for title, mapping in (
        ("Network", stats.by_network),
        ("Magnitude", stats.by_magnitude),
        ("Depth", stats.by_depth),
        ("Distance", stats.by_distance),
    ):
        if title == "Distance" and manifest_rows:
            mapping = _distance_mapping(manifest_rows)
            distance_note = True
        lines.append(f"### By {title.lower()}")
        lines.append("")
        lines.append("| Bin | Attempted | Physics pass | Gold | Ambiguous |")
        lines.append("|---|---:|---:|---:|---:|")
        for key in sorted(mapping):
            item = mapping[key]
            lines.append(
                f"| {key} | {item['attempted']:,} | {item['physics_pass']:,} | "
                f"{item['gold']:,} | {item['ambiguous']:,} |"
            )
        lines.append("")
    if distance_note:
        lines.append(
            "_Distance bins use stored windows only; physics-fail candidates "
            "are not binned by distance._"
        )
        lines.append("")

    lines.append("### Stations")
    lines.append("")
    station_items = sorted(
        stats.by_station.items(),
        key=lambda item: (-item[1]["attempted"], item[0]),
    )
    lines.append("| Station | Attempted | Physics pass | Gold | Ambiguous | Pass rate |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for station, item in station_items[:20]:
        lines.append(
            f"| {station} | {item['attempted']:,} | {item['physics_pass']:,} | "
            f"{item['gold']:,} | {item['ambiguous']:,} | "
            f"{_rate(item['physics_pass'], item['attempted'])} |"
        )
    lines.append("")
    lines.append("Full per-station table: `reports/qc_by_station.csv`.")
    lines.append("")

    lines.append("## Bias flags (agent adjudication)")
    lines.append("")
    flags = _bias_flags(stats)
    if flags:
        for flag in flags:
            lines.append(f"- {flag}")
    else:
        lines.append("- No systematic station/network bias above the configured screening rule.")
    lines.append("")

    lines.append("## Threshold recommendations")
    lines.append("")
    lines.append(_recommendations(stats, qc_config, cross_p, cross_s))
    lines.append("")

    lines.append("## Known limitations (must stay in README)")
    lines.append("")
    lines.append(
        "- **No analyst picks for YS/ZB in USGS or ISC.** USGS `phase-data` "
        "for these events contains picks only from distant permanent arrays "
        "(AU/IU/IM/GE/IR), not from the YS/ZB stations. The catalog arrival is "
        "therefore a TauP/iasp91 theoretical arrival from the USGS origin."
    )
    lines.append(
        "- **1-D TauP bias is seconds, not tenths of a second.** Measured "
        "catalog residuals in this dataset have a multi-second p90; the PRD "
        "strict ±0.15 s catalog gate therefore yields almost no windows "
        f"(strict pass: {stats.gold_strict:,}). The headline gold bucket uses "
        f"±{qc_config['consensus']['catalog_association_tolerance_s']} s "
        "catalog association, while cross-model agreement stays at the PRD "
        "±0.15 s."
    )
    lines.append(
        "- **Consensus is not expert validation.** Models can share systematic "
        "errors. LOMO flags are stored per window for M2; ambiguous windows are "
        "reported, not hidden."
    )
    lines.append(
        "- **Training labels are weak.** Train windows use USGS origin/TauP "
        "labels without gold QC; they are valid for weak supervision, not for "
        "headline evaluation."
    )
    lines.append(
        "- **Full 3-model adjudication runs on a deterministic sample** "
        f"({stats.qc_assessed:,} windows). GPD costs ~0.6 s/window at the "
        "configured stride 0.5 s on this CPU; the remaining physics-pass "
        "windows are weak-label train only. The gold and ambiguous counts "
        "below refer to the assessed sample, not to the entire weak-label pool."
    )
    lines.append("")

    if dataset_meta:
        lines.append("## Dataset artifacts")
        lines.append("")
        counts = dataset_meta.get("counts", {})
        sizes = dataset_meta.get("file_sizes_bytes", {})
        lines.append("| File | Windows | Bytes |")
        lines.append("|---|---:|---:|")
        for key in ("train", "gold", "ambiguous", "manifest"):
            if key == "manifest":
                n = len(manifest_rows)
            elif key == "ambiguous":
                n = counts.get("ambiguous_stored", 0)
            else:
                n = counts.get(key, 0)
            filename = "manifest.csv" if key == "manifest" else f"{key}.h5"
            lines.append(f"| {filename} | {n} | {sizes.get(key, 0):,} |")
        lines.append("")
        lines.append(f"Total data bytes: **{dataset_meta.get('data_bytes', 0):,}** "
                     f"(budget {data_config['disk']['data_budget_gb']} GB).")
        lines.append("")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # Machine-readable companion tables.
    csv_path = output_path.parent / "qc_by_station.csv"
    with open(csv_path, "w", newline="\n", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["station", "attempted", "physics_pass", "gold", "ambiguous", "physics_fail"]
        )
        for station, item in sorted(stats.by_station.items()):
            writer.writerow(
                [
                    station,
                    item["attempted"],
                    item["physics_pass"],
                    item["gold"],
                    item["ambiguous"],
                    item["physics_fail"],
                ]
            )
    (output_path.parent / "qc_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _distance_mapping(rows: list[dict]) -> dict[str, dict]:
    mapping: dict[str, dict] = defaultdict(
        lambda: {
            "attempted": 0,
            "physics_pass": 0,
            "gold": 0,
            "ambiguous": 0,
            "physics_fail": 0,
        }
    )
    for row in rows:
        key = distance_bin(float(row.get("distance_deg") or 0.0))
        item = mapping[key]
        item["attempted"] += 1
        item["physics_pass"] += 1
        item["gold"] += int(row.get("bucket") == "gold")
        item["ambiguous"] += int(row.get("ambiguous") == "True")
    return mapping


def _bias_flags(stats: StatsAccumulator) -> list[str]:
    flags: list[str] = []
    items = [
        (station, item)
        for station, item in stats.by_station.items()
        if item["attempted"] >= 10
    ]
    if items:
        pass_rates = [
            item["physics_pass"] / item["attempted"] for _, item in items
        ]
        median = float(np.median(pass_rates)) if pass_rates else 0.0
        for station, item in sorted(items, key=lambda pair: pair[1]["physics_pass"]):
            rate = item["physics_pass"] / item["attempted"]
            if rate < 0.5 * median:
                flags.append(
                    f"Station `{station}` passes physics at {100 * rate:.0f}% "
                    f"({item['physics_pass']}/{item['attempted']}), below half "
                    f"the median {100 * median:.0f}% — possible instrument/site issue."
                )
        zero_gold = [
            station
            for station, item in items
            if item["physics_pass"] >= 20 and item["gold"] == 0
        ]
        if zero_gold:
            flags.append(
                "Stations with ≥20 physics-pass windows but zero gold: "
                + ", ".join(f"`{station}`" for station in sorted(zero_gold)[:12])
                + "."
            )
    for network, item in stats.by_network.items():
        if item["attempted"] >= 100 and item["physics_pass"] / item["attempted"] < 0.5:
            flags.append(
                f"Network `{network}` has a low physics-pass rate "
                f"({item['physics_pass']}/{item['attempted']})."
            )
    if stats.model_errors:
        flags.append(
            "Model errors observed: "
            + "; ".join(
                f"{key} ×{count}" for key, count in stats.model_errors.most_common(5)
            )
            + "."
        )
    return flags


def _cross_diffs(rows: list[dict], phase: str) -> list[float]:
    """Minimum pairwise model offset difference for the assessed windows."""
    models = ("phasenet", "eqtransformer", "gpd")
    values: list[float] = []
    for row in rows:
        if row.get("qc_assessed") != "True":
            continue
        offsets = []
        for model in models:
            raw = row.get(f"{phase}_off_{model}", "")
            if raw not in ("", None):
                offsets.append(float(raw))
        if len(offsets) >= 2:
            values.append(
                min(
                    abs(first - second)
                    for index, first in enumerate(offsets)
                    for second in offsets[index + 1 :]
                )
            )
    return values


def _recommendations(
    stats: StatsAccumulator,
    qc_config: dict,
    cross_p: list[float],
    cross_s: list[float],
) -> str:
    cross = float(qc_config["consensus"]["cross_model_tolerance_s"])
    p90_p = percentile(cross_p, 90)
    p90_s = percentile(cross_s, 90)
    lines = []
    lines.append(
        f"- Cross-model ±{cross} s keeps p90 pairwise P/S differences at "
        f"{p90_p if p90_p is not None else float('nan'):.3f} s / "
        f"{p90_s if p90_s is not None else float('nan'):.3f} s. "
        "If this p90 exceeds the tolerance, the rule is selecting only the "
        "best-agreeing subset by construction; report it as such."
    )
    residual_p90 = [
        abs(value)
        for key, values in stats.residuals.items()
        if key.endswith("_p")
        for value in values
    ]
    p90_catalog = percentile(residual_p90, 90)
    lines.append(
        f"- Catalog/P-tau bias p90 is {p90_catalog if p90_catalog is not None else float('nan'):.2f} s. "
        "A ±0.15 s catalog gate is not meaningful with this 1-D reference; do "
        "not lower it without real analyst picks. Recommended action: keep the "
        "association tolerance explicitly documented, or obtain an analyst-pick "
        "catalog for the gold set in a future revision."
    )
    lines.append(
        "- If a station dominates failures or has zero gold with many windows, "
        "inspect its response/clock before using it for headlines; the "
        "`qc_by_station.csv` table is the audit trail."
    )
    lines.append(
        "- Re-run `make qc` after any threshold change; configs are the single "
        "source of truth and the manifest records the thresholds used."
    )
    return "\n".join(lines)
