"""USGS catalog, FDSN station metadata and TauP catalog arrivals.

USGS event products for YS/ZB contain **no analyst phase picks** (verified for
M1): the only arrivals available in USGS/ISC for these events are from distant
permanent arrays. Therefore the catalog arrival used here is the theoretical
P/S arrival from the USGS origin (location + depth) through TauP/iasp91. The
resulting multi-second bias is measured and documented in reports/qc_report.md.
"""

from __future__ import annotations

import csv
import io
import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from obspy import Inventory, UTCDateTime, read_inventory
from obspy.clients.fdsn import Client
from obspy.taup import TauPyModel

USGS_EVENT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

P_PHASES = ("p", "P", "Pn", "Pg")
S_PHASES = ("s", "S", "Sn", "Sg")


@dataclass
class StationEpoch:
    network: str
    station: str
    latitude: float
    longitude: float
    elevation: float
    start: UTCDateTime
    end: UTCDateTime
    prefix: str
    channels: dict[str, str] = field(default_factory=dict)  # Z/N/E -> code


def distance_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in degrees."""
    radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    km = 2 * radius_km * math.asin(math.sqrt(a))
    return km / 111.19


def _query_usgs(config: dict, start: str, end: str) -> str:
    region = config["region"]
    params = {
        "format": "csv",
        "starttime": start,
        "endtime": end,
        "minlatitude": region["minlatitude"],
        "maxlatitude": region["maxlatitude"],
        "minlongitude": region["minlongitude"],
        "maxlongitude": region["maxlongitude"],
        "minmagnitude": config["selection"]["min_magnitude"],
        "orderby": "time",
        "limit": 20000,
    }
    return USGS_EVENT_URL + "?" + urllib.parse.urlencode(params)


def fetch_events(config: dict, meta_dir: Path) -> list[dict]:
    """Download the USGS catalog per network period and cache the raw CSV.

    Querying each period separately prevents the 20k USGS row limit from
    dropping the old ZB (2008) or YS (2014-2016) events when GE (2010-2026) is
    added to the configuration.
    """
    meta_dir.mkdir(parents=True, exist_ok=True)
    raw_path = meta_dir / "usgs_events.csv"
    if raw_path.exists() and raw_path.stat().st_size > 100:
        rows = list(csv.DictReader(raw_path.read_text(encoding="utf-8").splitlines()))
    else:
        periods = sorted(
            {
                (network["period"][0], network["period"][1])
                for network in config["networks"].values()
            }
        )
        rows = []
        seen: set[str] = set()
        fieldnames: list[str] | None = None
        for start, end in periods:
            url = _query_usgs(config, start, end)
            request = urllib.request.Request(
                url, headers={"User-Agent": "spicker-m1/0.1"}
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                chunk = response.read().decode("utf-8")
            reader = csv.DictReader(io.StringIO(chunk))
            if fieldnames is None:
                fieldnames = list(reader.fieldnames or [])
            for row in reader:
                event_id = (row.get("id") or "").strip()
                if event_id and event_id not in seen:
                    seen.add(event_id)
                    rows.append(row)
        if fieldnames and rows:
            with open(raw_path, "w", newline="\n", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    events: list[dict] = []
    for row in rows:
        try:
            event = {
                "event_id": row["id"].strip(),
                "time": UTCDateTime(row["time"].strip()),
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "depth_km": float(row["depth"]),
                "magnitude": float(row["mag"]),
                "mag_type": row.get("magType", "").strip(),
                "nst": _safe_int(row.get("nst")),
                "gap": _safe_float(row.get("gap")),
                "rms": _safe_float(row.get("rms")),
                "horizontal_error_km": _safe_float(row.get("horizontalError")),
                "depth_error_km": _safe_float(row.get("depthError")),
                "place": row.get("place", "").strip(),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if event["depth_km"] < 0:
            continue
        events.append(event)
    events.sort(key=lambda item: item["time"])
    return events


def _safe_float(value: str | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: str | None) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def fetch_inventory(network: str, config: dict, meta_dir: Path) -> Inventory:
    """Fetch and cache the full StationXML for a network."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / f"{network}_stations.xml"
    period = config["networks"][network]["period"]
    if path.exists() and path.stat().st_size > 100:
        return read_inventory(str(path))
    client = Client("IRIS", timeout=config["download"]["timeout_s"])
    region = config["region"]
    try:
        inventory = client.get_stations(
            network=network,
            station="*",
            location="*",
            channel="*",
            level="channel",
            starttime=UTCDateTime(period[0]),
            endtime=UTCDateTime(period[1]),
            minlatitude=region["minlatitude"],
            maxlatitude=region["maxlatitude"],
            minlongitude=region["minlongitude"],
            maxlongitude=region["maxlongitude"],
        )
    except Exception:
        inventory = Inventory()
    inventory.write(str(path), format="STATIONXML")
    return inventory


def station_epochs(inventory: Inventory, network: str, config: dict) -> list[StationEpoch]:
    """Flatten a StationXML into station epochs with complete Z/N/E triples."""
    allowed_prefixes = set(config["networks"][network]["prefixes"])
    epochs: list[StationEpoch] = []
    for net in inventory:
        if net.code != network:
            continue
        for station in net:
            # Group channels by (prefix, start, end); Z12 and ZNE are normalised.
            groups: dict[tuple[str, str, str], dict[str, str]] = {}
            for channel in station:
                code = channel.code.upper()
                if len(code) < 3:
                    continue
                prefix = code[:2]
                if prefix not in allowed_prefixes:
                    continue
                suffix = code[-1]
                component = {
                    "Z": "Z",
                    "N": "N",
                    "E": "E",
                    "1": "N",
                    "2": "E",
                }.get(suffix)
                if component is None:
                    continue
                # UTCDateTime is not reliably hashable; use ISO strings as keys.
                key = (
                    prefix,
                    channel.start_date.isoformat()
                    if channel.start_date is not None
                    else "1900-01-01T00:00:00",
                    channel.end_date.isoformat()
                    if channel.end_date is not None
                    else "2599-12-31T23:59:59",
                )
                groups.setdefault(key, {})[component] = code
            for (prefix, start_iso, end_iso), components in groups.items():
                # Prefer true N/E names over 1/2 when both exist.
                if set(components) != {"Z", "N", "E"}:
                    continue
                epochs.append(
                    StationEpoch(
                        network=network,
                        station=station.code,
                        latitude=station.latitude,
                        longitude=station.longitude,
                        elevation=station.elevation,
                        start=UTCDateTime(start_iso),
                        end=UTCDateTime(end_iso),
                        prefix=prefix,
                        channels=components,
                    )
                )
    # Keep only prefixes the network explicitly prefers; if multiple epochs
    # overlap, stations_for_event picks the newest one.
    epochs.sort(key=lambda item: (item.station, item.start))
    return epochs


def stations_for_event(
    event: dict, epochs: list[StationEpoch], config: dict
) -> list[dict]:
    """Active stations within the distance limit, newest epoch per station."""
    selection = config["selection"]
    best: dict[str, dict] = {}
    for epoch in epochs:
        if not (epoch.start <= event["time"] <= epoch.end):
            continue
        distance = distance_deg(
            event["latitude"],
            event["longitude"],
            epoch.latitude,
            epoch.longitude,
        )
        if distance > selection["max_distance_deg"]:
            continue
        current = best.get(epoch.station)
        if current is None or epoch.start > current["epoch"].start:
            best[epoch.station] = {
                "epoch": epoch,
                "distance_deg": distance,
            }
    return [
        {
            "network": epoch.network,
            "station": epoch.station,
            "latitude": epoch.latitude,
            "longitude": epoch.longitude,
            "elevation": epoch.elevation,
            "prefix": epoch.prefix,
            "channels": dict(epoch.channels),
            "distance_deg": distance,
        }
        for epoch, distance in (
            (item["epoch"], item["distance_deg"]) for item in best.values()
        )
    ]


def channel_wildcard(network: str, config: dict) -> str:
    prefixes = config["networks"][network]["prefixes"]
    return ",".join(f"{prefix}?" for prefix in prefixes)


def catalog_arrivals(
    event: dict,
    station: dict,
    model: TauPyModel,
) -> tuple[float | None, float | None]:
    """Theoretical P and S travel times (seconds after origin) from USGS origin."""
    arrivals = model.get_travel_times_geo(
        source_depth_in_km=event["depth_km"],
        source_latitude_in_deg=event["latitude"],
        source_longitude_in_deg=event["longitude"],
        receiver_latitude_in_deg=station["latitude"],
        receiver_longitude_in_deg=station["longitude"],
        phase_list=["P", "S", "p", "s", "Pn", "Sn", "Pg", "Sg"],
    )
    p_time = next(
        (arrival.time for name in P_PHASES for arrival in arrivals if arrival.name == name),
        None,
    )
    s_time = next(
        (arrival.time for name in S_PHASES for arrival in arrivals if arrival.name == name),
        None,
    )
    return p_time, s_time


def build_queue(
    events: list[dict],
    epochs_by_network: dict[str, list[StationEpoch]],
    config: dict,
) -> list[dict]:
    """Events with enough active stations, grouped by network and time."""
    queue: list[dict] = []
    for network, network_cfg in config["networks"].items():
        start = UTCDateTime(network_cfg["period"][0])
        end = UTCDateTime(network_cfg["period"][1])
        for event in events:
            if not (start <= event["time"] <= end):
                continue
            stations = stations_for_event(event, epochs_by_network[network], config)
            if len(stations) < config["selection"]["min_stations_per_event"]:
                continue
            queue.append(
                {
                    "network": network,
                    "event": event,
                    "stations": stations,
                }
            )
    # Dense events first: more windows per FDSN request, same download cost.
    # This interleaves ZB/GE/YS by station count instead of spending the first
    # hours on the sparser YS events.
    queue.sort(
        key=lambda item: (
            -len(item["stations"]),
            item["event"]["time"],
        )
    )
    return queue


def write_meta(
    path: Path,
    events: list[dict],
    epochs_by_network: dict[str, list[StationEpoch]],
    config: dict,
) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "region": config["region"],
        "n_events": len(events),
        "events_by_year": {
            str(year): sum(1 for event in events if event["time"].year == year)
            for year in sorted({event["time"].year for event in events})
        },
        "stations": {
            network: sorted({epoch.station for epoch in epochs})
            for network, epochs in epochs_by_network.items()
        },
        "n_station_epochs": {
            network: len(epochs) for network, epochs in epochs_by_network.items()
        },
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
