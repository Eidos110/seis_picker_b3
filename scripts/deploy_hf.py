#!/usr/bin/env python
"""Deploy the private B3 ONNX and a public Streamlit Space.

The HF token is read only from the environment (default ``HF_TOKEN``) and is
never written to the repository. The ONNX is uploaded to a **private** model
repo; the public Space downloads it at runtime using a Space secret, so the
weights/dataset/checkpoints are not public.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_space_folder() -> Path:
    build = ROOT / "cache" / "hf_space_build"
    if build.exists():
        shutil.rmtree(build)
    (build / "configs").mkdir(parents=True)
    (build / "spicker" / "serve").mkdir(parents=True)
    shutil.copy(ROOT / "src" / "spicker" / "serve" / "app.py", build / "app.py")
    shutil.copy(ROOT / "configs" / "serve.yaml", build / "configs" / "serve.yaml")
    shutil.copy(ROOT / "src" / "spicker" / "__init__.py", build / "spicker" / "__init__.py")
    shutil.copy(
        ROOT / "src" / "spicker" / "serve" / "__init__.py",
        build / "spicker" / "serve" / "__init__.py",
    )
    shutil.copy(
        ROOT / "src" / "spicker" / "serve" / "picks.py",
        build / "spicker" / "serve" / "picks.py",
    )
    shutil.copy(ROOT / "deploy" / "hf_space" / "requirements.txt", build / "requirements.txt")
    shutil.copy(ROOT / "deploy" / "hf_space" / "README.md", build / "README.md")
    shutil.copy(ROOT / "deploy" / "hf_space" / "Dockerfile", build / "Dockerfile")
    return build


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--model-repo", default=None, help="default: <user>/seis-picker-b3")
    parser.add_argument("--space-repo", default=None, help="default: <user>/seis-picker-demo")
    parser.add_argument("--onnx", default="artifacts/phasenet_b3.onnx")
    parser.add_argument("--meta", default="artifacts/phasenet_b3.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    onnx = ROOT / args.onnx
    meta = ROOT / args.meta
    if not onnx.exists():
        raise SystemExit(f"missing private ONNX artifact: {onnx}")
    if not meta.exists():
        raise SystemExit(f"missing ONNX metadata: {meta}")

    build = build_space_folder()
    print(f"space folder: {build}")
    if args.dry_run:
        return 0

    token = os.environ.get(args.token_env)
    if not token:
        raise SystemExit(
            f"set {args.token_env} to a Hugging Face token with write access; "
            "the token is never committed"
        )

    from huggingface_hub import HfApi, whoami

    user = whoami(token=token)["name"]
    model_repo = args.model_repo or f"{user}/seis-picker-b3"
    space_repo = args.space_repo or f"{user}/seis-picker-demo"
    api = HfApi(token=token)

    print(f"user: {user}")
    print(f"private model repo: {model_repo}")
    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=onnx,
        path_in_repo="phasenet_b3.onnx",
        repo_id=model_repo,
        repo_type="model",
        commit_message="B3 ONNX (exp1-fix, corrected ZNE->ENZ)",
    )
    api.upload_file(
        path_or_fileobj=meta,
        path_in_repo="phasenet_b3.json",
        repo_id=model_repo,
        repo_type="model",
        commit_message="ONNX parity/latency metadata",
    )
    api.upload_file(
        path_or_fileobj=ROOT / "deploy" / "hf_space" / "MODEL_CARD.md",
        path_in_repo="README.md",
        repo_id=model_repo,
        repo_type="model",
        commit_message="private model card",
    )
    print("model uploaded (private)")

    print(f"public space: {space_repo}")
    secrets = [
        {"key": "HF_TOKEN", "value": token},
        {"key": "SPICKER_MODEL_REPO", "value": model_repo},
    ]
    try:
        api.create_repo(
            space_repo,
            repo_type="space",
            space_sdk="docker",
            private=False,
            exist_ok=True,
            space_secrets=secrets,
        )
    except Exception as exc:  # older API / permissions: set secrets separately
        print(f"space_secrets on create failed ({type(exc).__name__}); using add_space_secret")
        api.create_repo(
            space_repo,
            repo_type="space",
            space_sdk="docker",
            private=False,
            exist_ok=True,
        )
        for secret in secrets:
            api.add_space_secret(space_repo, secret["key"], secret["value"])
    api.upload_folder(
        folder_path=build,
        repo_id=space_repo,
        repo_type="space",
        commit_message="M5 Streamlit demo (private model via Space secret)",
    )
    url = f"https://huggingface.co/spaces/{space_repo}"
    print(f"deployed: {url}")

    if not args.no_wait:
        for attempt in range(30):
            runtime = api.get_space_runtime(space_repo)
            stage = getattr(runtime, "stage", "unknown")
            print(f"  build stage: {stage}")
            if stage in ("RUNNING", "BUILD_ERROR", "CONFIG_ERROR", "PAUSED"):
                break
            time.sleep(10)
        if stage != "RUNNING":
            print(
                "Space did not reach RUNNING; check the build logs at "
                f"{url}/tree/main and the runtime logs.",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
