#!/usr/bin/env python
"""M0 gate check for SeisPicker v0.3 (``make doctor``).

Checks, in order:
  1. Disk budget (PRD section 7: <= 1.9 GB project, >= 0.5 GB headroom).
  2. RAM (>= 8 GB total, >= 2 GB currently available).
  3. Required library versions and CPU-only torch.
  4. FDSN access: IRIS and GEOFON (station + dataselect), USGS (event).
  5. DESY weight host access (the SeisBench mirror).
  6. Downloads and loads the three pretrained models:
     PhaseNet (original, v2), EQTransformer (original, v3), GPD (original).

Writes ``results/M0-doctor.json`` and ``docs/WEIGHTS.md``.
Exit code 0 only if every gate passes.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as dist_version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
SEISBENCH_CACHE = CACHE / "seisbench"
WEIGHTS_CACHE = CACHE / "weights"

# Keep pretrained weights inside the project: reproducible and inspectable.
# Must be set before seisbench is imported.
os.environ["SEISBENCH_CACHE_ROOT"] = str(SEISBENCH_CACHE)

DISK_BUDGET_GB = 1.9
DISK_HEADROOM_GB = 0.5
RAM_MIN_TOTAL_GB = 8.0
RAM_MIN_AVAILABLE_GB = 2.0

HTTP_TIMEOUT_S = 45
HTTP_ATTEMPTS = 2

DESY_ROOT = "https://hifis-storage.desy.de/Helmholtz/HelmholtzAI/SeisBench"
MODEL_ROOT = f"{DESY_ROOT}/models/v3"
BACKUP_MIRROR = "https://seisbench.gfz.de/mirror/"

# Exact files verified on the DESY mirror on 2026-12-02.
# Sizes match the PRD's 1.1 MB / 1.6 MB / 6.7 MB (MiB).
MODELS = [
    {
        "key": "phasenet",
        "class": "PhaseNet",
        "role": "B1 zero-shot baseline + QC consensus member",
        "version": "2",
        "remote_pt": "original.pt.v2",
        "remote_json": "original.json.v2",
        "local_pt": "original.pt.v2",
        "local_json": "original.json.v2",
        "expected_bytes": 1_112_276,
        "license": "MIT",
        "upstream": "https://github.com/AI4EPS/PhaseNet/tree/master/model/190703-214543",
    },
    {
        "key": "eqtransformer",
        "class": "EQTransformer",
        "role": "B2 zero-shot baseline + QC consensus member",
        "version": "3",
        "remote_pt": "original.pt.v3",
        "remote_json": "original.json.v3",
        "local_pt": "original.pt.v3",
        "local_json": "original.json.v3",
        "expected_bytes": 1_597_711,
        "license": "MIT",
        "upstream": (
            "https://github.com/smousavi05/EQTransformer/blob/"
            "01bf112a00c1a3bbb43adb2c7dba3e21b5fbcdb9/"
            "ModelsAndSampleData/EqT_model_conservative.h5"
        ),
    },
    {
        "key": "gpd",
        "class": "GPD",
        "role": "QC consensus member (Ross et al. 2018)",
        "version": "1",
        # Remote uses the unsuffixed v1 files; SeisBench stores them with ".v1".
        "remote_pt": "original.pt",
        "remote_json": "original.json",
        "local_pt": "original.pt.v1",
        "local_json": "original.json.v1",
        "expected_bytes": 6_984_443,
        "license": "MIT",
        "upstream": (
            "https://github.com/interseismic/generalized-phase-detection/blob/"
            "ea81ef17d204797de6a99d277fd2b9407fc77df7/model_pol_best.hdf5"
        ),
    },
]

LIBRARIES = [
    ("obspy", "1.4"),
    ("seisbench", "0.10"),
    ("h5py", "3.8"),
    ("fsspec", "2023.1"),
    ("onnxruntime", "1.16"),
    ("torch", "2.0"),
    ("pytest", "7.0"),
    ("fastapi", "0.100"),
    ("uvicorn", "0.20"),
    ("streamlit", "1.25"),
]

FDSN_CHECKS = [
    {
        "name": "iris_station",
        "url": (
            "https://service.iris.edu/fdsnws/station/1/query"
            "?net=IU&sta=ANMO&level=station&format=text"
        ),
        "expect": ["#Network", "IU|ANMO"],
    },
    {
        "name": "iris_dataselect",
        "url": "https://service.iris.edu/fdsnws/dataselect/1/version",
        "expect": ["."],
    },
    {
        "name": "geofon_station",
        "url": (
            "https://geofon.gfz-potsdam.de/fdsnws/station/1/query"
            "?net=GE&sta=KWP&level=station&format=text"
        ),
        "expect": ["#Network", "GE|KWP"],
    },
    {
        "name": "geofon_dataselect",
        "url": "https://geofon.gfz-potsdam.de/fdsnws/dataselect/1/version",
        "expect": ["."],
    },
    {
        "name": "usgs_event",
        "url": (
            "https://earthquake.usgs.gov/fdsnws/event/1/query"
            "?format=text&limit=1&orderby=time&minmagnitude=6"
        ),
        "expect": ["#EventID", "|"],
    },
]

GATES: list[dict] = []


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def gate(name: str, ok: bool, detail: str) -> bool:
    GATES.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<28} {detail}")
    return bool(ok)


def section(title: str) -> None:
    print(f"\n{title}")


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", value)
    return tuple(int(p) for p in parts[:3]) or (0,)


def at_least(value: str | None, minimum: str) -> bool:
    if value is None:
        return False
    a, b = _version_tuple(value), _version_tuple(minimum)
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)) >= b + (0,) * (width - len(b))


def dir_size(path: Path, exclude: tuple[str, ...] = (".git", "cache/tmp")) -> int:
    total = 0
    for current, dirnames, filenames in os.walk(path):
        rel_current = Path(current).relative_to(path).as_posix()
        dirnames[:] = [
            d
            for d in dirnames
            if (rel_current + "/" + d if rel_current != "." else d) not in exclude
        ]
        for filename in filenames:
            try:
                total += (Path(current) / filename).stat().st_size
            except OSError:
                pass
    return total


# --------------------------------------------------------------------------- #
# 1. Disk
# --------------------------------------------------------------------------- #
def check_disk() -> dict:
    section(f"[1/6] Disk budget (target <= {DISK_BUDGET_GB} GB + headroom)")
    usage = shutil.disk_usage(str(ROOT))
    free_gb = usage.free / 1024**3
    total_gb = usage.total / 1024**3
    needed_gb = DISK_BUDGET_GB + DISK_HEADROOM_GB
    footprint = dir_size(ROOT)
    footprint_gb = footprint / 1024**3
    gate(
        "disk_free_space",
        free_gb >= needed_gb,
        f"{free_gb:.2f} GB free of {total_gb:.2f} GB on {ROOT.drive} "
        f"(need >= {needed_gb:.2f} GB)",
    )
    gate(
        "disk_project_budget",
        footprint_gb <= DISK_BUDGET_GB,
        f"current project footprint {footprint_gb:.3f} GB "
        f"({footprint / 1024**2:.0f} MiB, budget <= {DISK_BUDGET_GB} GB)",
    )
    return {
        "drive": ROOT.drive,
        "free_gb": round(free_gb, 3),
        "total_gb": round(total_gb, 3),
        "required_free_gb": round(needed_gb, 3),
        "project_footprint_gb": round(footprint_gb, 3),
        "budget_gb": DISK_BUDGET_GB,
    }


# --------------------------------------------------------------------------- #
# 2. RAM
# --------------------------------------------------------------------------- #
def memory_bytes() -> tuple[int, int]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
        return 0, 0

    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            info = {
                key.strip(): value.strip()
                for key, value in (line.split(":", 1) for line in handle if ":" in line)
            }
        total = int(info["MemTotal"].split()[0]) * 1024
        available = int(info.get("MemAvailable", info["MemFree"]).split()[0]) * 1024
        return total, available
    except Exception:
        return 0, 0


def check_ram() -> dict:
    section(f"[2/6] RAM (target >= {RAM_MIN_TOTAL_GB} GB total)")
    total, available = memory_bytes()
    total_gb = total / 1024**3
    available_gb = available / 1024**3
    gate(
        "ram_total",
        total_gb >= RAM_MIN_TOTAL_GB,
        f"{total_gb:.1f} GB total (need >= {RAM_MIN_TOTAL_GB} GB)",
    )
    gate(
        "ram_available",
        available_gb >= RAM_MIN_AVAILABLE_GB,
        f"{available_gb:.1f} GB available now "
        f"(need >= {RAM_MIN_AVAILABLE_GB} GB)",
    )
    return {
        "total_gb": round(total_gb, 2),
        "available_gb": round(available_gb, 2),
        "required_total_gb": RAM_MIN_TOTAL_GB,
    }


# --------------------------------------------------------------------------- #
# 3. Libraries
# --------------------------------------------------------------------------- #
def check_libraries() -> dict:
    section("[3/6] Library versions (CPU-only)")
    found: dict[str, str | None] = {}
    for name, minimum in LIBRARIES:
        try:
            value = dist_version(name)
        except PackageNotFoundError:
            value = None
        found[name] = value
        gate(
            f"lib_{name}",
            at_least(value, minimum),
            f"{value or 'MISSING'} (need >= {minimum})",
        )

    try:
        import torch

        cuda_build = torch.version.cuda
        gate(
            "torch_cpu_only",
            cuda_build is None,
            f"torch {torch.__version__}, CUDA build={cuda_build}, "
            f"threads={torch.get_num_threads()}",
        )
        found["torch"] = torch.__version__
        found["torch_threads"] = str(torch.get_num_threads())
    except Exception as exc:  # pragma: no cover - environment dependent
        gate("torch_cpu_only", False, f"torch import failed: {exc}")

    return found


# --------------------------------------------------------------------------- #
# 4. FDSN
# --------------------------------------------------------------------------- #
def http_request(url: str, method: str = "GET", timeout: int = HTTP_TIMEOUT_S) -> dict:
    request = urllib.request.Request(
        url,
        method=method,
        headers={
            "User-Agent": "spicker-doctor/0.1 (M0 gate check)",
            "Accept": "*/*",
        },
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(262_144) if method == "GET" else b""
            length = response.headers.get("Content-Length")
            return {
                "ok": 200 <= response.status < 300,
                "status": response.status,
                "seconds": time.perf_counter() - started,
                "bytes": int(length) if length and length.isdigit() else len(body),
                "body": body.decode("utf-8", "replace"),
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        return {
            "ok": False,
            "status": exc.code,
            "seconds": time.perf_counter() - started,
            "bytes": 0,
            "body": "",
            "error": f"HTTP {exc.code}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "seconds": time.perf_counter() - started,
            "bytes": 0,
            "body": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def http_with_retry(url: str, method: str = "GET") -> dict:
    last: dict = {}
    for attempt in range(HTTP_ATTEMPTS):
        last = http_request(url, method=method)
        last["attempts"] = attempt + 1
        if last["ok"]:
            return last
        if attempt + 1 < HTTP_ATTEMPTS:
            time.sleep(1.0)
    return last


def check_fdsn() -> dict:
    section("[4/6] FDSN access (IRIS / GEOFON / USGS)")
    results: dict[str, dict] = {}
    for check in FDSN_CHECKS:
        result = http_with_retry(check["url"])
        missing = [marker for marker in check["expect"] if marker not in result["body"]]
        ok = result["ok"] and not missing
        detail = (
            f"HTTP {result['status']} in {result['seconds'] * 1000:.0f} ms"
            f" ({result['bytes']} bytes)"
        )
        if missing:
            detail += f"; missing markers {missing}"
        if result["error"]:
            detail += f"; {result['error']}"
        gate(f"fdsn_{check['name']}", ok, detail)
        results[check["name"]] = {
            "url": check["url"],
            "ok": ok,
            "status": result["status"],
            "seconds": round(result["seconds"], 3),
            "bytes": result["bytes"],
            "error": result["error"],
        }
    return results


# --------------------------------------------------------------------------- #
# 5. DESY weights host
# --------------------------------------------------------------------------- #
def check_desy() -> dict:
    section("[5/6] DESY weight host (SeisBench mirror)")
    results: dict[str, dict] = {}
    for model in MODELS:
        url = f"{MODEL_ROOT}/{model['key']}/{model['remote_pt']}"
        result = http_with_retry(url, method="HEAD")
        if not result["ok"] and result["status"] in (403, 405, 501):
            result = http_with_retry(url, method="GET")
        size_ok = result["bytes"] == model["expected_bytes"]
        ok = result["ok"] and size_ok
        detail = (
            f"HTTP {result['status']} in {result['seconds'] * 1000:.0f} ms, "
            f"{result['bytes']} bytes"
        )
        if not size_ok:
            detail += f" (expected {model['expected_bytes']})"
        if result["error"]:
            detail += f"; {result['error']}"
        gate(f"desy_{model['key']}", ok, detail)
        results[model["key"]] = {
            "url": url,
            "ok": ok,
            "status": result["status"],
            "seconds": round(result["seconds"], 3),
            "bytes": result["bytes"],
            "expected_bytes": model["expected_bytes"],
            "error": result["error"],
        }

    backup = http_request(BACKUP_MIRROR, method="HEAD")
    print(
        f"  [INFO] backup mirror {'reachable' if backup['ok'] else 'unreachable'}: "
        f"{BACKUP_MIRROR} (HTTP {backup['status']})"
    )
    results["backup_mirror"] = {
        "url": BACKUP_MIRROR,
        "ok": backup["ok"],
        "status": backup["status"],
    }
    return results


# --------------------------------------------------------------------------- #
# 6. Weights download + manifest
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_weights() -> dict:
    section("[6/6] Pretrained weights (download + load)")
    WEIGHTS_CACHE.mkdir(parents=True, exist_ok=True)
    SEISBENCH_CACHE.mkdir(parents=True, exist_ok=True)

    import seisbench
    from seisbench import models as seisbench_models

    entries: dict[str, dict] = {}
    total_bytes = 0

    for model in MODELS:
        model_dir = SEISBENCH_CACHE / "models" / "v3" / model["key"]
        started = time.perf_counter()
        error = None
        loaded = False
        weights_version = None
        try:
            cls = getattr(seisbench_models, model["class"])
            instance = cls.from_pretrained("original")
            loaded = True
            weights_version = getattr(instance, "weights_version", None)
        except Exception as exc:  # pragma: no cover - network/model dependent
            error = f"{type(exc).__name__}: {exc}"
        seconds = time.perf_counter() - started

        pt_path = model_dir / model["local_pt"]
        json_path = model_dir / model["local_json"]
        # Be tolerant if SeisBench changes its local revision suffix.
        if not pt_path.exists():
            candidates = [
                path
                for path in sorted(model_dir.glob("original.pt*"))
                if not path.name.endswith(".partial")
            ]
            if candidates:
                pt_path = candidates[-1]
        if not json_path.exists():
            candidates = [
                path
                for path in sorted(model_dir.glob("original.json*"))
                if not path.name.endswith(".partial")
            ]
            if candidates:
                json_path = candidates[-1]

        size = pt_path.stat().st_size if pt_path.exists() else 0
        checksum = sha256_file(pt_path) if pt_path.exists() else None
        size_ok = size == model["expected_bytes"]
        ok = loaded and pt_path.exists() and size_ok and checksum is not None
        detail = (
            f"{pt_path.name} {size} bytes, loaded in {seconds:.1f}s"
            if loaded
            else f"download/load failed: {error}"
        )
        if loaded and not size_ok:
            detail += f" (expected {model['expected_bytes']})"
        if loaded and pt_path.exists():
            detail += f", sha256 {checksum[:12]}..."
        gate(f"weights_{model['key']}", ok, detail)

        docstring = None
        if json_path.exists():
            try:
                docstring = json.loads(json_path.read_text(encoding="utf-8")).get(
                    "docstring"
                )
            except Exception:
                docstring = None

        entries[model["key"]] = {
            "key": model["key"],
            "class": model["class"],
            "role": model["role"],
            "weight_name": "original",
            "weights_version": weights_version,
            "local_pt": pt_path.relative_to(ROOT).as_posix()
            if pt_path.exists()
            else None,
            "local_json": (
                json_path.relative_to(ROOT).as_posix() if json_path.exists() else None
            ),
            "size_bytes": size,
            "expected_bytes": model["expected_bytes"],
            "sha256": checksum,
            "remote_url": f"{MODEL_ROOT}/{model['key']}/{model['remote_pt']}",
            "license": model["license"],
            "upstream_source": model["upstream"],
            "docstring": docstring,
            "loaded": loaded,
            "load_seconds": round(seconds, 3),
            "error": error,
        }
        total_bytes += size

    gate(
        "weights_total_size",
        total_bytes > 0,
        f"{total_bytes} bytes ({total_bytes / 1024**2:.2f} MiB) across "
        f"{len(MODELS)} models",
    )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seisbench_version": seisbench.__version__,
        "seisbench_cache_root": SEISBENCH_CACHE.relative_to(ROOT).as_posix(),
        "remote_root": seisbench.remote_root,
        "models": entries,
        "total_bytes": total_bytes,
    }
    manifest_path = WEIGHTS_CACHE / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    write_weights_doc(manifest)
    return manifest


def write_weights_doc(manifest: dict) -> None:
    """Human-readable provenance committed to the repo."""
    rows = []
    checksums = []
    for key, entry in manifest["models"].items():
        upstream = entry["upstream_source"]
        rows.append(
            "| {class_} | `{file}` | {size:,} B | v{ver} | {license_} | "
            "[upstream]({upstream}) |".format(
                class_=entry["class"],
                file=entry["local_pt"] or entry["remote_url"],
                size=entry["size_bytes"],
                ver=entry.get("weights_version") or "1",
                license_=entry["license"],
                upstream=upstream,
            )
        )
        checksums.append(f"{entry['sha256']}  {entry['local_pt']}")

    document = f"""# Pretrained weights — provenance (M0)

Auto-generated by `scripts/doctor.py`. Do **not** edit by hand.

The three models are downloaded from the official **DESY SeisBench mirror**
(`{manifest['remote_root']}`) into the local, gitignored cache
`{manifest['seisbench_cache_root']}/models/v3/`.

SeisBench itself is MIT-licensed. Each original checkpoint was published under
the MIT licence by its authors; SeisBench converted the checkpoints to PyTorch.

| Model | Local file | Size | Weights | Licence | Original source |
|---|---|---|---|---|---|
{'\n'.join(rows)}

## Checksums (SHA-256)

```
{'\n'.join(checksums)}
```

## Reproduce

```bash
make doctor
```

Generated: {manifest['generated_at']} · SeisBench {manifest['seisbench_version']}
"""
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "WEIGHTS.md").write_text(document, encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 72)
    print(" SeisPicker v0.3 — M0 doctor")
    print(f" Python {platform.python_version()} · {platform.platform()}")
    print(f" Project {ROOT}")
    print("=" * 72)

    started = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "project_root": str(ROOT),
        "thresholds": {
            "disk_budget_gb": DISK_BUDGET_GB,
            "disk_headroom_gb": DISK_HEADROOM_GB,
            "ram_min_total_gb": RAM_MIN_TOTAL_GB,
            "ram_min_available_gb": RAM_MIN_AVAILABLE_GB,
        },
    }

    report["disk"] = check_disk()
    report["ram"] = check_ram()
    report["libraries"] = check_libraries()
    report["fdsn"] = check_fdsn()
    report["desy"] = check_desy()
    report["weights"] = check_weights()

    elapsed = time.perf_counter() - started
    passed = sum(1 for item in GATES if item["ok"])
    failed = [item for item in GATES if not item["ok"]]
    report["gates"] = GATES
    report["summary"] = {
        "passed": passed,
        "failed": len(failed),
        "total": len(GATES),
        "all_passed": not failed,
        "elapsed_seconds": round(elapsed, 3),
    }

    out = RESULTS / "M0-doctor.json"
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("\n" + "=" * 72)
    print(f" RESULT: {passed}/{len(GATES)} gates passed in {elapsed:.1f}s")
    if failed:
        print(" FAILED GATES:")
        for item in failed:
            print(f"   - {item['name']}: {item['detail']}")
    else:
        print(" ALL GATES GREEN")
    print(f" Report: {out.relative_to(ROOT)}")
    print(f" Weights manifest: {(WEIGHTS_CACHE / 'MANIFEST.json').relative_to(ROOT)}")
    print("=" * 72)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
