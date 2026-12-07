> **Status update:** the deployed demo uses **Gradio + ZeroGPU** at
> <https://huggingface.co/spaces/Kaido1/seis-picker-demo> (free, public code,
> private model). This Streamlit Community Cloud document is kept as an
> alternative path if you prefer a Streamlit frontend.

# Deploy the demo for free — Streamlit Community Cloud

Hugging Face now requires a **PRO** subscription for Gradio/Docker Spaces on
free CPU (`402 Payment Required`); only Static Spaces are free, and a Static
Space cannot use a private model. This path keeps the model private and the
demo public, at zero cost.

## Why not HF Static / public model

- A Static Space would serve the ONNX to every visitor, exposing a training
  result. The dataset, checkpoints and ONNX are private by project policy.
- A Streamlit Community Cloud app runs server-side, so it can download the
  private ONNX with a secret; visitors only see inference results.

## Steps

1. **Push this repository to a private GitHub repo.** The `.gitignore` already
   excludes `data/`, `cache/`, `checkpoints/`, `artifacts/` and split files.
   Do **not** force-add them. The private ONNX lives in the private HF model
   repo `Kaido1/seis-picker-b3` (created during M5); it is not in Git.

2. Go to <https://share.streamlit.io> → **New app**:
   - Repository: your private GitHub repo, branch `main`.
   - Main file path: `src/spicker/serve/app.py`.
   - Python: 3.12.
   - Advanced settings → Requirements file:
     `deploy/hf_space/requirements.txt`.

3. In the app **Secrets** (TOML), add:
   ```toml
   HF_TOKEN = "<read-only HF token with access to Kaido1/seis-picker-b3>"
   SPICKER_MODEL_REPO = "Kaido1/seis-picker-b3"
   ```
   Use a **read-only** token for the app. Do not reuse the write token that was
   used to upload the model; rotate/delete it after deployment.

4. Deploy. On first load the app downloads `phasenet_b3.onnx` from the private
   HF model repo into a temp cache; subsequent loads reuse it. No dataset or
   checkpoint is in the GitHub repo or the app container.

5. Verify:
   - P and S picks appear for the synthetic example (P ≈ 4.86 s, S ≈ 14.72 s).
   - Upload a private `3×3001 @100 Hz` `.npz` and check picks.
   - Measure p95 latency (target ≤ 1 s; local ONNX p95 ≈ 60 ms).

## Alternative: Hugging Face PRO

If the account is upgraded to PRO, the prepared `scripts/deploy_hf.py` deploys
the same app as a Docker Space:

```bash
HF_TOKEN=<write-token> python scripts/deploy_hf.py
```

It creates the private model repo (already exists), a public Docker Space on
port 7860, and injects `HF_TOKEN` + `SPICKER_MODEL_REPO` as Space secrets. The
public Space never contains the weights; it downloads them with the secret.

## Privacy checklist

- [x] `data/`, `checkpoints/`, `artifacts/` gitignored.
- [x] `results/M3/*/split.json` gitignored (event IDs).
- [x] No real waveforms/samples bundled; synthetic example only.
- [x] Model private; Space/Streamlit Cloud uses a secret at runtime.
- [x] App disclaimer: automatic picks, not analyst-verified, consensus bias.
