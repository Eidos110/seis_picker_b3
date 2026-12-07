"""FDSN download and window extraction for M1.

The raw miniSEED stream is kept in memory only; nothing is written to
``data/tmp`` until the per-event HDF5 shard is complete. This satisfies the
PRD R3 mitigation ("delete miniSEED immediately") more strongly than a tmp file.
"""

from __future__ import annotations

import hashlib
import statistics
import time
from dataclasses import dataclass

import numpy as np
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.taup import TauPyModel

from spicker.data.catalog import catalog_arrivals, channel_wildcard
from spicker.data.manifest import scale_to_int16, waveform_sha256, window_id
from spicker.qc.consensus import evaluate_consensus, unassessed_verdict
from spicker.qc.physics import check_window, component_letter
from spicker.qc.picks import ModelEnsemble


def download_event_stream(
    client: Client, event: dict, config: dict, network: str
) -> Stream | None:
    """One FDSN request for all stations of an event (in-memory)."""
    download = config["download"]
    start = event["time"] - float(download["pre_origin_s"])
    end = event["time"] + float(download["post_origin_s"])
    channel = channel_wildcard(network, config)
    last_error = None
    for attempt in range(int(download["retries"])):
        try:
            stream = client.get_waveforms(
                network, "*", "*", channel, start, end
            )
            if len(stream):
                return stream
            return None
        except FDSNNoDataException:
            return None
        except Exception as exc:  # timeouts, throttling, malformed responses
            last_error = exc
            if attempt + 1 < int(download["retries"]):
                time.sleep(2.0 * (attempt + 1))
    if last_error is not None:
        raise last_error
    return None


def select_station_traces(
    stream: Stream, station: str, prefix: str
) -> list:
    traces = [
        trace
        for trace in stream
        if trace.stats.station == station and trace.stats.channel.startswith(prefix)
    ]
    if not traces:
        return []
    by_component: dict[str, list] = {"Z": [], "N": [], "E": []}
    for trace in traces:
        component = component_letter(trace)
        if component is not None:
            by_component[component].append(trace)
    # A gap inside a component yields multiple traces; reject rather than fill.
    if any(len(values) != 1 for values in by_component.values()):
        return []
    return [by_component[key][0] for key in ("Z", "N", "E")]


def resample_station(traces: list, sampling_rate: float) -> Stream:
    stream = Stream(traces=[trace.copy() for trace in traces])
    for trace in stream:
        trace.detrend("demean")
    if any(
        abs(float(trace.stats.sampling_rate) - sampling_rate) > 1e-6
        for trace in stream
    ):
        stream.resample(sampling_rate)
    stream.sort(["channel"])
    return stream


def cut_exact(stream: Stream, start: UTCDateTime, n_samples: int) -> Stream | None:
    """Cut exactly n_samples at 100 Hz; return None if coverage is insufficient."""
    rate = 100.0
    duration = n_samples / rate
    for trace in stream:
        if trace.stats.starttime > start:
            return None
        # Allow half a sample of rounding tolerance.
        if trace.stats.endtime < start + duration - 0.005:
            return None
    cut = stream.copy()
    cut.trim(start, start + duration, nearest_sample=True)
    for trace in cut:
        data = np.asarray(trace.data)
        if data.size < n_samples:
            return None
        if data.size > n_samples:
            trace.data = data[:n_samples]
        trace.stats.starttime = start
        trace.stats.sampling_rate = rate
    return cut


def _median_p_offset(picks: dict) -> float | None:
    offsets = [
        value
        for value in (
            getattr(picks.get(key), "p_offset", None)
            for key in picks
        )
        if value is not None
    ]
    return statistics.median(offsets) if offsets else None


def should_assess(event_id: str, network: str, station: str, p_catalog: UTCDateTime, fraction: float) -> bool:
    """Deterministic stratified QC sample (stable across reruns)."""
    if fraction >= 1.0:
        return True
    if fraction <= 0.0:
        return False
    key = f"{event_id}|{network}|{station}|{p_catalog.isoformat()}".encode("utf-8")
    value = int(hashlib.sha1(key).hexdigest()[:8], 16) % 10_000
    return value < int(round(fraction * 10_000))


def process_station(
    *,
    event: dict,
    station: dict,
    stream: Stream,
    ensemble: ModelEnsemble,
    taup: TauPyModel,
    config: dict,
    qc_config: dict,
    assess: bool | None = None,
) -> dict:
    """Extract/QC one event-station pair.

    Returns a result dict with ``record`` (None if rejected) plus diagnostics
    used by the aggregate QC report.
    """
    download = config["download"]
    selection = config["selection"]
    gates = qc_config["physics_gates"]
    rate = float(gates["sampling_rate_hz"])

    p_time, s_time = catalog_arrivals(event, station, taup)
    if p_time is None or s_time is None:
        return {"record": None, "physics_reasons": ["no_taupp_arrival"], "picks": {}}
    if s_time - p_time > float(selection["max_s_p_seconds"]):
        return {"record": None, "physics_reasons": ["s_p_too_long"], "picks": {}}

    traces = []
    for prefix in config["networks"][station["network"]]["prefixes"]:
        traces = select_station_traces(stream, station["station"], prefix)
        if len(traces) == 3:
            break
    if len(traces) != 3:
        return {"record": None, "physics_reasons": ["components"], "picks": {}}
    prepared = resample_station(traces, rate)

    p_catalog = event["time"] + p_time
    s_catalog = event["time"] + s_time

    qc_start = p_catalog - float(download["qc_window_pre_p_s"])
    qc = cut_exact(prepared, qc_start, int(download["qc_window_samples"]))
    if qc is None:
        return {"record": None, "physics_reasons": ["coverage_qc"], "picks": {}}
    p_index_qc = int(round((p_catalog - qc_start) * rate))
    physics_qc = check_window(
        qc,
        p_index_qc,
        qc_config,
        window_samples=int(download["qc_window_samples"]),
    )
    if not physics_qc.ok:
        return {
            "record": None,
            "physics_reasons": physics_qc.reasons,
            "snr_db": physics_qc.snr_db,
            "picks": {},
        }

    fraction = float(qc_config.get("coverage", {}).get("sample_fraction", 1.0))
    if assess is None:
        assessed = should_assess(
            event["event_id"],
            station["network"],
            station["station"],
            p_catalog,
            fraction,
        )
    else:
        assessed = bool(assess)

    if assessed:
        picks = ensemble.classify(qc, p_catalog, s_catalog)
        pick_dict = {key: value.as_dict() for key, value in picks.items()}
        consensus = evaluate_consensus(pick_dict, qc_config)
        p_center_offset = _median_p_offset(picks)
        pre_store = float(download["store_pre_p_s"])
    else:
        picks = {}
        pick_dict = {}
        consensus = unassessed_verdict()
        p_center_offset = None
        pre_store = float(download.get("store_pre_p_s_weak", 10.0))

    p_center = (
        p_catalog + p_center_offset if p_center_offset is not None else p_catalog
    )
    store_start = p_center - pre_store
    stored = cut_exact(prepared, store_start, int(gates["window_samples"]))
    if stored is None:
        # Fall back to a catalog-centred window if model centring falls outside.
        store_start = p_catalog - pre_store
        stored = cut_exact(prepared, store_start, int(gates["window_samples"]))
    if stored is None:
        return {
            "record": None,
            "physics_reasons": ["coverage_store"],
            "picks": pick_dict,
            "consensus": consensus,
        }

    p_index_store = int(round((p_catalog - store_start) * rate))
    if assessed:
        # The window is centred on the consensus P (store_pre_p_s before it),
        # so SNR must be measured around that P, not the catalog P.
        snr_index = int(round(pre_store * rate))
    else:
        snr_index = p_index_store
        if not (0 <= snr_index < int(gates["window_samples"])):
            snr_index = int(pre_store * rate)
    physics_store = check_window(stored, snr_index, qc_config)
    if not physics_store.ok:
        return {
            "record": None,
            "physics_reasons": physics_store.reasons,
            "snr_db": physics_store.snr_db,
            "picks": pick_dict,
            "consensus": consensus,
        }

    by_component = {component_letter(trace): trace for trace in stored}
    waveform = np.stack(
        [np.asarray(by_component[key].data, dtype=np.float64) for key in "ZNE"]
    )
    scaled, scale = scale_to_int16(waveform)
    start_iso = store_start.isoformat()
    identifier = window_id(event["event_id"], station["network"], station["station"], start_iso)

    record = {
        "window_id": identifier,
        "bucket": consensus["bucket"],
        "qc_assessed": bool(assessed),
        "ambiguous": bool(consensus["ambiguous"]),
        "ambiguous_stored": bool(consensus["ambiguous"]),
        "network": station["network"],
        "station": station["station"],
        "event_id": event["event_id"],
        "event_time": event["time"].isoformat(),
        "event_latitude": round(event["latitude"], 5),
        "event_longitude": round(event["longitude"], 5),
        "event_depth_km": round(event["depth_km"], 2),
        "magnitude": round(event["magnitude"], 2),
        "distance_deg": round(station["distance_deg"], 4),
        "window_start_utc": start_iso,
        "p_catalog_utc": p_catalog.isoformat(),
        "s_catalog_utc": s_catalog.isoformat(),
        "p_cat_offset_s": round((p_catalog - store_start), 3),
        "s_cat_offset_s": round((s_catalog - store_start), 3),
        "snr_db": round(float(physics_store.snr_db), 3)
        if physics_store.snr_db is not None
        else "",
        "scale": round(scale, 8),
        "p_off_phasenet": _round(pick_dict.get("phasenet", {}).get("p_offset")),
        "s_off_phasenet": _round(pick_dict.get("phasenet", {}).get("s_offset")),
        "p_conf_phasenet": _round(pick_dict.get("phasenet", {}).get("p_confidence")),
        "s_conf_phasenet": _round(pick_dict.get("phasenet", {}).get("s_confidence")),
        "p_off_eqtransformer": _round(
            pick_dict.get("eqtransformer", {}).get("p_offset")
        ),
        "s_off_eqtransformer": _round(
            pick_dict.get("eqtransformer", {}).get("s_offset")
        ),
        "p_conf_eqtransformer": _round(
            pick_dict.get("eqtransformer", {}).get("p_confidence")
        ),
        "s_conf_eqtransformer": _round(
            pick_dict.get("eqtransformer", {}).get("s_confidence")
        ),
        "p_off_gpd": _round(pick_dict.get("gpd", {}).get("p_offset")),
        "s_off_gpd": _round(pick_dict.get("gpd", {}).get("s_offset")),
        "p_conf_gpd": _round(pick_dict.get("gpd", {}).get("p_confidence")),
        "s_conf_gpd": _round(pick_dict.get("gpd", {}).get("s_confidence")),
        "cross_model_pass": bool(consensus["cross_model_pass"]),
        "catalog_assoc_pass": bool(consensus["catalog_assoc_pass"]),
        "catalog_strict_pass": bool(consensus["catalog_strict_pass"]),
        "pair_models": consensus["pair_models"],
        "pair_assoc_models": consensus["pair_assoc_models"],
        "lomo_phasenet": bool(consensus["lomo_phasenet"]),
        "lomo_eqtransformer": bool(consensus["lomo_eqtransformer"]),
        "lomo_gpd": bool(consensus["lomo_gpd"]),
        "lomo_strict_phasenet": bool(consensus["lomo_strict_phasenet"]),
        "lomo_strict_eqtransformer": bool(consensus["lomo_strict_eqtransformer"]),
        "lomo_strict_gpd": bool(consensus["lomo_strict_gpd"]),
        "gold_lomo_ready": bool(consensus["gold_lomo_ready"]),
        "reasons": "|".join(consensus["reasons"]),
        "waveform_sha256": waveform_sha256(scaled),
        "n_samples": int(gates["window_samples"]),
    }

    secondary = None
    if bool(download.get("secondary_s_window", False)):
        secondary_pre = float(download.get("secondary_pre_s", 5.0))
        s_start = s_catalog - secondary_pre
        if abs(float(s_start - store_start)) > 0.02:
            st_secondary = cut_exact(
                prepared, s_start, int(gates["window_samples"])
            )
            if st_secondary is not None:
                physics_secondary = check_window(
                    st_secondary, int(round(secondary_pre * rate)), qc_config
                )
                if physics_secondary.ok:
                    by_component_s = {
                        component_letter(trace): trace for trace in st_secondary
                    }
                    waveform_s = np.stack(
                        [
                            np.asarray(by_component_s[key].data, dtype=np.float64)
                            for key in "ZNE"
                        ]
                    )
                    scaled_s, scale_s = scale_to_int16(waveform_s)
                    start_s_iso = s_start.isoformat()
                    identifier_s = window_id(
                        event["event_id"],
                        station["network"],
                        station["station"],
                        start_s_iso,
                    )
                    secondary = {
                        "record": {
                            "window_id": identifier_s,
                            "bucket": "train",
                            "qc_assessed": False,
                            "ambiguous": False,
                            "ambiguous_stored": False,
                            "network": station["network"],
                            "station": station["station"],
                            "event_id": event["event_id"],
                            "event_time": event["time"].isoformat(),
                            "event_latitude": round(event["latitude"], 5),
                            "event_longitude": round(event["longitude"], 5),
                            "event_depth_km": round(event["depth_km"], 2),
                            "magnitude": round(event["magnitude"], 2),
                            "distance_deg": round(station["distance_deg"], 4),
                            "window_start_utc": start_s_iso,
                            "p_catalog_utc": p_catalog.isoformat(),
                            "s_catalog_utc": s_catalog.isoformat(),
                            "p_cat_offset_s": round(
                                (p_catalog - s_start), 3
                            ),
                            "s_cat_offset_s": round((s_catalog - s_start), 3),
                            "snr_db": round(float(physics_secondary.snr_db), 3)
                            if physics_secondary.snr_db is not None
                            else "",
                            "scale": round(scale_s, 8),
                            "reasons": "secondary_s_window",
                            "waveform_sha256": waveform_sha256(scaled_s),
                            "n_samples": int(gates["window_samples"]),
                        },
                        "waveform": scaled_s,
                        "scale": scale_s,
                    }

    return {
        "record": record,
        "secondary": secondary,
        "physics_reasons": [],
        "snr_db": physics_store.snr_db,
        "picks": pick_dict,
        "consensus": consensus,
        "scale": scale,
        "waveform": scaled,
    }


def _round(value: float | None) -> float | str:
    return "" if value is None else round(float(value), 4)
