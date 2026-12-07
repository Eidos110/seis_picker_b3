# Deployment and privacy

The project uses **public code + private assets**. The GitHub repository and the
public Hugging Face Space contain source, configs, tests, reports and figures;
they never contain FDSN waveforms, split event IDs, checkpoints or ONNX weights.

## What runs where

| Component | Location | Visibility |
|---|---|---|
| Source, configs, tests, reports, figures | GitHub + Space repo | public |
| FDSN waveform dataset, `manifest.csv` | local / private storage | private |
| M3 split event IDs (`results/M3/*/split.json`) | local | private |
| Checkpoints (`checkpoints/M3/exp1-fix/`) | local | private |
| ONNX `phasenet_b3.onnx` (1.10 MB) | private HF model repo `Kaido1/seis-picker-b3` | private |
| Live demo | <https://huggingface.co/spaces/Kaido1/seis-picker-demo> | public UI, private model |

The public Space downloads the ONNX at startup with the `HF_TOKEN` and
`SPICKER_MODEL_REPO` Space secrets. Visitors can call the UI/API but cannot
download the weights.

## Local serving

```bash
# requires the private checkpoint (not in the public repo)
make m5-export          # artifacts/phasenet_b3.onnx + artifacts/phasenet_b3.json
make demo               # Streamlit at http://127.0.0.1:8501
make api                # FastAPI /pick at http://127.0.0.1:8000
make gif                # docs/hero.gif (synthetic example)
make test               # 70 tests
```

Input contract: float32 `(3, 3001)` in **ZNE** order @100 Hz. The ONNX wrapper
reorders to ENZ, normalises per channel and applies softmax; the picker blinds
250 samples at each edge to match `PhaseNet.classify`.

Measured latency: ONNX CPU p95 **60 ms**; FastAPI `/pick` p95 **33 ms**;
public Gradio round-trip **3.6–3.8 s** (plot serialization + SSE + ZeroGPU
proxy). The 1 s target is met at the model/serving layer, not at the interactive
UI layer.

## Hugging Face Gradio + ZeroGPU (deployed)

Hugging Face's free `cpu-basic` rejects new Docker/Streamlit Spaces with HTTP
402. The free Python-SDK path is **Gradio on ZeroGPU** (`zero-a10g`); this is what
the live demo uses.

Space runtime requirements:

- `sdk: gradio`, `sdk_version: 5.50.0`, `python_version: "3.12"`.
- `requirements.txt`: `spaces>=0.51.3`, `onnxruntime`, `numpy`, `matplotlib`,
  `huggingface_hub`.
- **ZeroGPU startup contract:** at least one function decorated with
  `@spaces.GPU` must exist, even for a CPU-only app. The app has a never-called
  `_zero_present()` for this purpose; without it the controller kills the app
  with `No @spaces.GPU function detected`.
- Space secrets: `HF_TOKEN` (read-only token with access to the private model
  repo) and `SPICKER_MODEL_REPO=Kaido1/seis-picker-b3`.
- The model is downloaded in `app.py` at import/startup; no weights are in the
  Space repo.

Deploy/update:

```bash
HF_TOKEN=<write-or-read-token> python scripts/deploy_hf_gradio.py
```

The script creates/updates the private model repo and the public Space, uploads
`app.py`, `picks.py`, `requirements.txt`, `README.md`, and sets the two secrets.
Logs: `https://huggingface.co/spaces/Kaido1/seis-picker-demo/logs`.

### Docker/Streamlit on HF PRO

If the account has PRO, `scripts/deploy_hf.py` deploys the same ONNX picker as a
Docker Space on port 7860 with the Streamlit app in `deploy/hf_space/`. This is
not the deployed free path.

### Streamlit Community Cloud (alternative)

If Gradio is not desired, `deploy/streamlit_cloud.md` documents a free
Streamlit Community Cloud deployment: private GitHub repo + `st.secrets`
(`HF_TOKEN`, `SPICKER_MODEL_REPO`), requirements
`deploy/hf_space/requirements.txt`.

## Privacy checklist

- [x] `data/`, `cache/`, `checkpoints/`, `artifacts/` gitignored.
- [x] M3 split event IDs gitignored.
- [x] Old invalid runs and invalidated reports gitignored.
- [x] No real waveforms/samples in the public repo or Space; synthetic example
      is generated in-app.
- [x] Public Space repo contains only `app.py`, `picks.py`, `requirements.txt`,
      `README.md`.
- [x] Model weights private; accessed with a Space secret.

## Token hygiene

The Space was bootstrapped with a write token. **Rotate that token** and replace
the `HF_TOKEN` Space secret with a **fine-grained read-only** token scoped to the
private model repo. Never commit tokens, `.env` files or model artifacts. The
local `.env` is not used by the repository; secrets belong in the Space /
Streamlit settings.
