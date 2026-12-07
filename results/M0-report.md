# M0 Report — Setup & Gate

| | |
|---|---|
| **Milestone** | M0 — Setup & Gate (PRD v0.3, minggu 1) |
| **Tanggal** | 2026-12-02 |
| **Status** | ✅ **LULUS** — 27/27 gate hijau |
| **Project root** | `<repo>` |
| **Lingkup** | Hanya M0. M1 belum dimulai. |

---

## 1. Ringkasan

M0 selesai dan acceptance terpenuhi:

- venv di D: dengan `--system-site-packages`, 10 pustaka wajib terpasang.
- `make doctor` hijau: **27/27 gate**, 20,8 s dengan cache hangat (102,8 s
  saat pertama kali, termasuk unduh 9,25 MiB bobot).
- Tiga bobot resmi terunduh dari mirror **DESY SeisBench**, ukuran cocok
  dengan PRD, SHA-256 tercatat, lisensi MIT terdokumentasi.
- Benchmark PhaseNet asli di CPU: **125,3 window/s** untuk forward+backward
  (batch 16) → **1,06 menit/epoch** untuk 8.000 window (pure compute).
  Antar-run berkisar 1,06–1,44 menit/epoch (92,8–125,3 window/s).
- 8 unit test lulus; kerangka CI GitHub Actions tersedia.
- `results/M0-doctor.json`, `results/M0-benchmark.json`, dan
  `docs/WEIGHTS.md` dihasilkan otomatis.

---

## 2. Lingkungan

| Item | Nilai |
|---|---|
| OS | Windows 10 Pro 10.0.19045, x64 |
| CPU | Intel Core i5-5200U, 2 core / 4 thread, 2,2 GHz |
| RAM | 11,9 GB total; 6,13 GB tersedia saat gate |
| Disk project | D: 368,98 GB total; **11,39 GB free** |
| Python | 3.12.10 |
| venv | `<repo>\.venv` (`--system-site-packages`) |
| Ukuran venv | **216 MB** (di bawah alokasi 0,5 GB) |
| Torch | 2.11.0+cpu (CUDA build = None), 2 thread |

### Catatan instalasi

- Drive **C: hanya tersisa ±47 MB**; percobaan `pip install` pertama gagal
  (`Errno 28: No space left on device`) karena temp pip berada di C:.
  Solusi: `TMPDIR/TEMP/TMP` diarahkan ke `D:\...\cache\tmp` dan
  `--no-cache-dir`. Instalasi ulang berhasil.
- `--system-site-packages` membuat venv mewarisi torch/streamlit/fastapi
  yang sudah ada, sehingga venv tetap 216 MB dan budget disk aman.
- `make` tidak terpasang di mesin ini. GNU Make 4.4.1 portabel dipasang di
  `tools/bin/make.exe` (gitignored) dengan shim kecil di
  `%USERPROFILE%\bin\make` dan `make.cmd`. CI memakai `make` bawaan
  `ubuntu-latest`.

---

## 3. Hasil gate `make doctor`

**27/27 PASS**, exit code 0. Sumber angka: `results/M0-doctor.json`.

### 3.1 Disk & RAM

| Gate | Ambang | Aktual | Status |
|---|---|---|---|
| `disk_free_space` | ≥ 2,40 GB free | **11,39 GB** free di D: | PASS |
| `disk_project_budget` | ≤ 1,9 GB | **0,220 GB** (≈225 MiB) | PASS |
| `ram_total` | ≥ 8,0 GB | **11,9 GB** | PASS |
| `ram_available` | ≥ 2,0 GB | **6,13 GB** | PASS |

### 3.2 Versi pustaka

| Pustaka | Terpasang | Minimum | Status |
|---|---|---|---|
| obspy | 1.5.2 | 1.4 | PASS |
| seisbench | 0.13.0 | 0.10 | PASS |
| h5py | 3.16.0 | 3.8 | PASS |
| fsspec | 2026.2.0 | 2023.1 | PASS |
| onnxruntime | 1.29.0 | 1.16 | PASS |
| torch | 2.11.0+cpu | 2.0 | PASS |
| pytest | 9.0.2 | 7.0 | PASS |
| fastapi | 0.109.0 | 0.100 | PASS |
| uvicorn | 0.27.0 | 0.20 | PASS |
| streamlit | 1.56.0 | 1.25 | PASS |
| `torch_cpu_only` | CUDA build = None | — | PASS |

### 3.3 Akses FDSN

| Layanan | Endpoint | HTTP | Latensi | Payload | Status |
|---|---|---|---|---|---|
| IRIS station | `service.iris.edu/fdsnws/station/1/query` (IU.ANMO) | 200 | 1.868 ms | 401 B | PASS |
| IRIS dataselect | `service.iris.edu/fdsnws/dataselect/1/version` | 200 | 1.487 ms | 6 B | PASS |
| GEOFON station | `geofon.gfz-potsdam.de/fdsnws/station/1/query` (GE.KWP) | 200 | 890 ms | 184 B | PASS |
| GEOFON dataselect | `geofon.gfz-potsdam.de/fdsnws/dataselect/1/version` | 200 | 769 ms | 5 B | PASS |
| USGS event | `earthquake.usgs.gov/fdsnws/event/1/query` | 200 | 852 ms | 253 B | PASS |

Semua endpoint mengembalikan payload yang diharapkan (header katalog/stasiun,
bukan halaman error). Backup mirror `seisbench.gfz.de/mirror/` juga reachable
(HTTP 200).

### 3.4 Host bobot DESY & unduhan

| Model | URL (DESY, `models/v3/...`) | HTTP | Unduh/load dingin | Byte | Status |
|---|---|---|---|---|---|
| PhaseNet | `phasenet/original.pt.v2` | 200 | 18,7 s | 1.112.276 | PASS |
| EQTransformer | `eqtransformer/original.pt.v3` | 200 | 18,2 s | 1.597.711 | PASS |
| GPD | `gpd/original.pt` | 200 | 36,4 s | 6.984.443 | PASS |
| **Total** | | | | **9.694.430 B (9,25 MiB)** | PASS |

Ukuran persis sama dengan yang diverifikasi via HTTP `HEAD` dan dengan
angka PRD (1,1 / 1,6 / 6,7 MB). Muat ulang dari cache: 0,2–0,5 s per model.

#### Provenance & lisensi (ringkas)

| Model | File lokal | Versi | SHA-256 | Lisensi | Sumber asli |
|---|---|---|---|---|---|
| PhaseNet | `cache/seisbench/models/v3/phasenet/original.pt.v2` | v2 | `184dd85b896eebf8d5967ee15a722a477fa2e4ce479a3b113ecbcb8a6419113f` | MIT | [AI4EPS/PhaseNet](https://github.com/AI4EPS/PhaseNet/tree/master/model/190703-214543) |
| EQTransformer | `cache/seisbench/models/v3/eqtransformer/original.pt.v3` | v3 | `c363c59dfb4562ba3b1356fb03dc9c776bbcfe3384b5db22e5ee3689de0a4df9` | MIT | [smousavi05/EQTransformer](https://github.com/smousavi05/EQTransformer/blob/01bf112a00c1a3bbb43adb2c7dba3e21b5fbcdb9/ModelsAndSampleData/EqT_model_conservative.h5) |
| GPD | `cache/seisbench/models/v3/gpd/original.pt.v1` | v1 | `4bb54c3728095e6dc4f7f16f4483c7f6dcb47a794bb5f110725680c16591d46c` | MIT | [interseismic/generalized-phase-detection](https://github.com/interseismic/generalized-phase-detection/blob/ea81ef17d204797de6a99d277fd2b9407fc77df7/model_pol_best.hdf5) |

Metadata SeisBench untuk ketiga bobot menyatakan *"Originally published under
MIT License"*. SeisBench sendiri MIT. Detail lengkap + checksum:
[`docs/WEIGHTS.md`](../docs/WEIGHTS.md); manifest mesin:
`cache/weights/MANIFEST.json`.

Catatan: SeisBench menyimpan GPD sebagai `original.pt.v1` secara lokal,
walaupun file di DESY bernama `original.pt` (v1 tanpa suffix). Doctor
memverifikasi kedua hal ini.

---

## 4. Benchmark PhaseNet asli (CPU)

Sumber: `results/M0-benchmark.json`. Metode: model `PhaseNet.from_pretrained
("original")`, bobot v2, 268.443 parameter; input `(batch, 3, 3001)`
(30,01 s @ 100 Hz, ENZ); `torch 2.11.0+cpu`, 2 thread; warmup 2 iterasi;
10 iterasi inference / 5 iterasi training per batch. **Pure compute** — tanpa
DataLoader, normalisasi, atau augmentasi.

### 4.1 Inference (`eval`, `torch.inference_mode`)

| Batch | window/s | ms/window | p95 per batch |
|---|---|---|---|
| 1 | 104,75 | 9,55 | 12,0 ms |
| 8 | 267,44 | 3,74 | 44,5 ms |
| 16 | 417,38 | 2,40 | 48,7 ms |

Latensi satu window (30 run): mean **7,15 ms**, p50 6,78 ms,
**p95 10,67 ms**, max 10,99 ms. Antar-run: p95 10,7–17,9 ms. Jauh di bawah
target serving p95 ≤ 1.000 ms (M5), dengan margin ~56–94×.

### 4.2 Forward + backward + Adam

| Batch | window/s | s/step | Estimasi 8.000 window |
|---|---|---|---|
| 8 | 103,49 | 0,077 | 1,29 menit/epoch |
| **16** | **125,31** | **0,128** | **1,06 menit/epoch** |

Run sebelumnya (mesin lebih terbebani) memberi 67,30 / 92,85 window/s untuk
batch 8 / 16, yaitu 1,98 / 1,44 menit/epoch. Rentang antar-run:
**1,06–1,44 menit/epoch**. Sanity check independen (8 step, batch 16):
108,6 window/s → 1,23 menit/epoch — konsisten di dalam rentang.

### 4.3 Kesimpulan estimasi

- **Aktual (pure compute): 1,06 menit/epoch** untuk 8.000 window, batch 16
  (rentang 1,06–1,44 antar-run).
- Estimasi PRD: 50 menit/epoch (asumsi 2,7 window/s). Rasio aktual/PRD =
  **0,021–0,029×** — asumsi PRD ~35–47× lebih konservatif di mesin ini.
- 5–8 epoch ≈ **5–12 menit compute**, bukan 4–7 jam. Angka end-to-end akan
  lebih tinggi setelah I/O HDF5 + augmentasi + validasi; karena itu M3 wajib
  mengukur ulang sebelum mengunci rencana training.
- Implikasi positif: ruang untuk early stopping, 2 eksperimen, dan evaluasi
  LOMO tetap nyaman di dalam anggaran waktu.

> **Kejujuran metodologis:** benchmark ini mengukur compute murni dan
> memakai tensor acak. Ia tidak membuktikan kualitas picking dan tidak
> memperhitungkan biaya data pipeline. Angka “menit/epoch” di README adalah
> estimasi compute, bukan janji durasi training end-to-end.

---

## 5. Budget disk (PRD §7)

| Komponen | Alokasi | Aktual M0 |
|---|---|---|
| venv | 0,5 GB | **0,216 GB** |
| train | 0,8 GB | 0 GB (M1) |
| eval | 0,1 GB | 0 GB (M1) |
| checkpoints | 0,2 GB | 0 GB (M3) |
| tmp | 0,3 GB | ~0 GB |
| **Total** | **1,9 GB** | **0,220 GB** (seluruh repo, termasuk bobot) |

Free space D: 11,39 GB. Budget guard `disk_free_space` mensyaratkan
≥ 2,4 GB free (1,9 GB budget + 0,5 GB headroom) — terpenuhi dengan margin
besar.

---

## 6. Checklist acceptance M0 (PRD §6)

- [x] venv `<repo>\.venv`, `--system-site-packages`.
- [x] obspy, seisbench, h5py, fsspec, onnxruntime, torch CPU, pytest,
      fastapi, uvicorn, streamlit terpasang & terverifikasi.
- [x] `make doctor`: disk, RAM, versi lib, FDSN (IRIS/GEOFON/USGS),
      host bobot DESY — semua hijau.
- [x] 3 bobot terunduh: PhaseNet 1,06 MiB, EQTransformer 1,52 MiB,
      GPD 6,66 MiB; sumber + lisensi + SHA-256 dicatat.
- [x] Benchmark PhaseNet asli: forward+backward dan inference;
      estimasi epoch diperbarui di README.
- [x] `results/M0-report.md` (dokumen ini), `results/M0-doctor.json`,
      `results/M0-benchmark.json`, `docs/WEIGHTS.md`.
- [x] Struktur repo §12 + `Makefile` + `pyproject.toml` + README +
      `.github/workflows/ci.yml` (kerangka).
- [x] `make test`: **8/8 test lulus** (struktur, config, budget, window,
      consensus, physics gates, LOMO, provenance bobot).
- [ ] **M1 belum dimulai** (sesuai instruksi: berhenti setelah M0).

### Perintah reproduksi

```bash
cd <repo>
make doctor     # 27/27 gates
make benchmark  # PhaseNet CPU numbers
make test       # 8 passed
```

---

## 7. Deviasi & catatan terbuka

1. **Project root** mengikuti instruksi sesi: `<repo>`
   (PRD menulis `D:/seis-picker-v3`). Isi struktur sama dengan §12.
2. **C: hampir penuh** (±47 MB). Semua artefak besar di D:; pip temp
   diarahkan ke D:. Jangan jalankan pip tanpa `TMPDIR` di D: sampai C:
   dibersihkan.
3. **GNU Make** tidak ada di mesin; dipasang portable di `tools/bin/` +
   shim `%USERPROFILE%\bin`. Tidak memengaruhi CI Linux.
4. **GPD local filename** `original.pt.v1` (konvensi SeisBench) vs remote
   `original.pt`; sudah ditangani dan didokumentasikan.
5. **Git**: direktori belum di-`git init`/commit karena tidak diminta.
   CI skeleton siap dipakai setelah repo di-push.
6. **Angka benchmark** bergantung beban mesin; ulangi `make benchmark` pada
   kondisi idle sebelum memakai angka untuk keputusan kapasitas M3.
