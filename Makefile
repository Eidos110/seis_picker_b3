# SeisPicker v0.3 — developer entry points.
# On Windows, GNU Make is provided by tools/bin/make.exe (see README).

VENV ?= .venv
ifeq ($(OS),Windows_NT)
PY := $(VENV)/Scripts/python.exe
else
PY := $(VENV)/bin/python
endif

.PHONY: help venv doctor benchmark m1 m2 m3 m3-bench m3-eval m4 m5-export demo api gif test all clean

help:
	@echo "SeisPicker v0.3 - M0/M1/M2/M3/M4/M5"
	@echo "  make doctor     Check M0 gates and fetch the 3 pretrained weights"
	@echo "  make benchmark  Benchmark original PhaseNet on CPU"
	@echo "  make m1         Build the M1 dataset + auto-QC report"
	@echo "  make m2         Run B0/B1/B2 baselines on LOMO gold + figures/report"
	@echo "  make m3-bench   Time an end-to-end B3 training epoch (no checkpoint)"
	@echo "  make m3         Fine-tune B3 (exp1) and evaluate it on gold_PhaseNet"
	@echo "  make m3-eval    Re-evaluate the existing B3 checkpoint"
	@echo "  make m4         Full 4-model LOMO eval + error analysis + figures"
	@echo "  make m5-export  Export the private B3 ONNX (requires the M3 checkpoint)"
	@echo "  make demo       Run the Streamlit demo locally"
	@echo "  make api        Run the local FastAPI /pick service"
	@echo "  make gif        Generate docs/hero.gif (synthetic, privacy-safe)"
	@echo "  make test       Run the unit tests"
	@echo "  make all        doctor + benchmark + test"

venv:
	python -m venv --system-site-packages $(VENV)

doctor:
	$(PY) scripts/doctor.py

benchmark:
	$(PY) scripts/benchmark_phasenet.py

m1:
	$(PY) scripts/build_dataset.py --data-dir data

m2:
	$(PY) scripts/run_baselines.py
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_m2_report.py

m3-bench:
	$(PY) scripts/train_b3.py --measure

# Long CPU run. PRD §6 M3 caps this at two experiments (results/M3/exp1, exp2).
m3:
	$(PY) scripts/train_b3.py --run-name exp1
	$(PY) scripts/eval_b3.py

m3-eval:
	$(PY) scripts/eval_b3.py

m4:
	$(PY) scripts/make_m4_eval.py

m5-export:
	$(PY) scripts/export_onnx.py

demo:
	$(PY) -m streamlit run src/spicker/serve/app.py

api:
	$(PY) -m uvicorn spicker.serve.api:app --host 127.0.0.1 --port 8000

gif:
	$(PY) scripts/make_gif.py

test:
	$(PY) -m pytest -q

all: doctor benchmark test

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', 'src/spicker/__pycache__', 'tests/__pycache__')]"
