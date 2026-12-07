#!/usr/bin/env python
"""Deploy the Gradio + ZeroGPU Space (public code, private ONNX assets).

ZeroGPU Gradio Spaces are the free path confirmed by the user's existing
`cleaner-ai-log` Space. The ONNX is uploaded to the private model repo and
fetched at startup using Space secrets.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build() -> Path:
    folder = ROOT / "cache" / "hf_gradio_build"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy(ROOT / "deploy" / "hf_gradio" / "app.py", folder / "app.py")
    shutil.copy(ROOT / "src" / "spicker" / "serve" / "picks.py", folder / "picks.py")
    shutil.copy(ROOT / "deploy" / "hf_gradio" / "requirements.txt", folder / "requirements.txt")
    shutil.copy(ROOT / "deploy" / "hf_gradio" / "README.md", folder / "README.md")
    return folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--model-repo", default=None)
    parser.add_argument("--space-repo", default=None)
    parser.add_argument("--onnx", default="artifacts/phasenet_b3.onnx")
    parser.add_argument("--meta", default="artifacts/phasenet_b3.json")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    folder = build()
    print(f"build folder: {folder}")
    if args.dry_run:
        return 0

    token = os.environ.get(args.token_env)
    if not token:
        raise SystemExit(f"set {args.token_env} (never committed)")

    from huggingface_hub import HfApi, SpaceHardware, whoami

    user = whoami(token=token)["name"]
    model_repo = args.model_repo or f"{user}/seis-picker-b3"
    space_repo = args.space_repo or f"{user}/seis-picker-demo"
    api = HfApi(token=token)
    print(f"user {user}; model {model_repo}; space {space_repo}")

    if not args.skip_model:
        onnx = ROOT / args.onnx
        meta = ROOT / args.meta
        if not onnx.exists() or not meta.exists():
            raise SystemExit("missing ONNX/metadata; run scripts/export_onnx.py")
        api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=onnx,
            path_in_repo="phasenet_b3.onnx",
            repo_id=model_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=meta,
            path_in_repo="phasenet_b3.json",
            repo_id=model_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=ROOT / "deploy" / "hf_space" / "MODEL_CARD.md",
            path_in_repo="README.md",
            repo_id=model_repo,
            repo_type="model",
        )
        print("private model uploaded")

    secrets = [
        {"key": "HF_TOKEN", "value": token},
        {"key": "SPICKER_MODEL_REPO", "value": model_repo},
    ]
    try:
        api.create_repo(
            space_repo,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=SpaceHardware("zero-a10g"),
            private=False,
            exist_ok=True,
            space_secrets=secrets,
        )
    except Exception as exc:
        print(f"create_repo failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "If this is the free-tier restriction, create a blank Gradio Space on "
            "huggingface.co (SDK Gradio, hardware ZeroGPU) and rerun with "
            "--space-repo <user>/<name>; the script will upload into it.",
            file=sys.stderr,
        )
        return 1

    api.upload_folder(
        folder_path=folder,
        repo_id=space_repo,
        repo_type="space",
        commit_message="SeisPicker B3 Gradio demo (private model via secrets)",
    )
    url = f"https://huggingface.co/spaces/{space_repo}"
    print(f"deployed: {url}")

    if not args.no_wait:
        stage = "unknown"
        for _ in range(30):
            runtime = api.get_space_runtime(space_repo)
            stage = getattr(runtime, "stage", "unknown")
            print(f"  stage: {stage}")
            if stage in ("RUNNING", "BUILD_ERROR", "CONFIG_ERROR", "PAUSED", "SLEEPING"):
                break
            time.sleep(10)
        if stage in ("BUILD_ERROR", "CONFIG_ERROR"):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
