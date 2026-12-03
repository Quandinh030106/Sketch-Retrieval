#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Package the lightweight CS232 TH2 submission archive (`CS232_TH2_Submission.zip`)
and build the Hugging Face Space deployment bundle (`deploy_hf_space/`).
"""

import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_ZIP = PROJECT_ROOT / "CS232_TH2_Submission.zip"
HF_DEPLOY_DIR = PROJECT_ROOT / "deploy_hf_space"

EXCLUDE_DIR_NAMES = {"__pycache__", ".ipynb_checkpoints", "deploy_hf_space", "checkpoints", ".git"}
EXCLUDE_FILES = {"CS232_TH2_Submission.zip", "CS232_TH2_Dataset_50imgs_10queries.zip"}


def build_submission_zip() -> None:
    if SUBMISSION_ZIP.exists():
        SUBMISSION_ZIP.unlink()

    count = 0
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
                continue
            if rel.name in EXCLUDE_FILES or path.suffix == ".pyc":
                continue
            zf.write(path, arcname=f"CS232_TH2/{rel.as_posix()}")
            count += 1

    size_mb = SUBMISSION_ZIP.stat().st_size / (1024 * 1024)
    print(f"[DONE] Created submission ZIP: {SUBMISSION_ZIP} ({count} files, {size_mb:.2f} MB)")


def build_hf_deploy_bundle() -> None:
    if HF_DEPLOY_DIR.exists():
        shutil.rmtree(HF_DEPLOY_DIR)
    HF_DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(PROJECT_ROOT / "demo_app.py", HF_DEPLOY_DIR / "app.py")
    shutil.copytree(
        PROJECT_ROOT / "core",
        HF_DEPLOY_DIR / "core",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(PROJECT_ROOT / "data", HF_DEPLOY_DIR / "data")
    if (PROJECT_ROOT / "cache").exists():
        shutil.copytree(PROJECT_ROOT / "cache", HF_DEPLOY_DIR / "cache")
    if (PROJECT_ROOT / "outputs" / "benchmark_comparison.json").exists():
        (HF_DEPLOY_DIR / "outputs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            PROJECT_ROOT / "outputs" / "benchmark_comparison.json",
            HF_DEPLOY_DIR / "outputs" / "benchmark_comparison.json",
        )

    (HF_DEPLOY_DIR / "README.md").write_text(
        """---
title: CS232 Sketch-to-Image Retrieval (5 Confusable Classes)
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
license: mit
---

# CS232 TH2 — So sánh Canny + HOG vs Asymmetric LoRA-CLIP (5 Lớp Kiến Trúc Tương Đồng)
""",
        encoding="utf-8",
    )

    (HF_DEPLOY_DIR / "requirements.txt").write_text(
        """torch>=2.0.0
torchvision>=0.15.0
clip @ git+https://github.com/openai/CLIP.git
opencv-python-headless>=4.8.0
Pillow>=9.5.0
numpy>=1.24.0
huggingface-hub>=0.20.0
ftfy>=6.1.1
regex>=2023.0.0
""",
        encoding="utf-8",
    )
    print(f"[DONE] Created Hugging Face Space deploy bundle: {HF_DEPLOY_DIR}")


if __name__ == "__main__":
    build_hf_deploy_bundle()
    build_submission_zip()
