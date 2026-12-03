#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the curated CS232 TH2 dataset (50 Gallery Photos + 10 Query Sketches)
across 5 visually confusable architectural/structural classes from Sketchy:
  - Group 1 (tall/towered structures): castle, skyscraper, church
  - Group 2 (wooden facades/frames)  : door, cabin

Usage:
    python scripts/build_dataset.py
"""

import csv
import json
import random
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image
import numpy as np

SKETCHY_ROOT = Path(r"D:\PROJECTS\Sketch-to-Image Retrieval\data\sketchy")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GALLERY_DIR = DATA_DIR / "gallery"
QUERIES_DIR = DATA_DIR / "queries"
DEMO_UNSEEN_DIR = DATA_DIR / "demo_unseen_queries"

SPLIT2_UNSEEN = {
    "cabin", "cow", "dolphin", "door", "giraffe",
    "helicopter", "mouse", "pear", "raccoon", "rhinoceros",
    "saw", "scissors", "seagull", "skyscraper", "songbird",
    "sword", "tree", "wading_bird", "wheelchair", "windmill",
    "window",
}

CLASS_VI_MAP = {
    "castle": "Lâu đài",
    "skyscraper": "Tòa nhà chọc trời",
    "church": "Nhà thờ",
    "door": "Cánh cửa",
    "cabin": "Nhà gỗ",
}

SIMILARITY_GROUP_MAP = {
    "castle": "Nhóm 1: Kiến trúc cao tầng / tháp (castle-skyscraper-church)",
    "skyscraper": "Nhóm 1: Kiến trúc cao tầng / tháp (castle-skyscraper-church)",
    "church": "Nhóm 1: Kiến trúc cao tầng / tháp (castle-skyscraper-church)",
    "door": "Nhóm 2: Khung cửa & mặt tiền gỗ (door-cabin)",
    "cabin": "Nhóm 2: Khung cửa & mặt tiền gỗ (door-cabin)",
}

# Visually curated indices from sorted photo/test-sketch lists
# Chosen so Group 1 (castle/skyscraper/church) and Group 2 (door/cabin)
# contain confusable silhouettes & angles to reveal model failure modes.
CURATED_SELECTION: Dict[str, Dict[str, object]] = {
    "castle": {
        "photo_indices": [0, 1, 3, 4, 6, 7, 10, 11, 13, 14],
        "queries": [
            "n02980441_12999-7.png",  # Classic multi-tower castle
            "n02980441_14546-5.png",  # Tall gothic spired castle (confusable with church/skyscraper)
        ],
        "extra_demo": None,
    },
    "skyscraper": {
        "photo_indices": [0, 1, 2, 3, 4, 5, 7, 8, 10, 13],
        "queries": [
            "n04233124_11196-5.png",  # Classic grid skyscraper
            "n04233124_13714-5.png",  # Stepped tower with spire (confusable with church/castle)
        ],
        "extra_demo": "n04233124_11849-2.png",
    },
    "church": {
        "photo_indices": [0, 1, 3, 4, 6, 7, 10, 11, 13, 15],
        "queries": [
            "n03028079_10375-4.png",  # Classic church with cross
            "n03028079_14310-7.png",  # Tall twin rectangular towers (confusable with skyscraper/castle)
        ],
        "extra_demo": "n03028079_16635-3.png",
    },
    "door": {
        "photo_indices": [0, 1, 2, 4, 5, 6, 7, 10, 12, 16],
        "queries": [
            "n03222176_8573-1.png",   # Pointed arch wooden doorway (confusable with cabin/church)
            "n03222176_9909-6.png",   # Classic rectangular door
        ],
        "extra_demo": "n03222176_16166-10.png",
    },
    "cabin": {
        "photo_indices": [0, 1, 4, 5, 6, 8, 9, 12, 13, 16],
        "queries": [
            "n02932400_15466-1.png",  # Front-facing cabin facade with centered door
            "n02932400_16983-2.png",  # Narrow vertical log cabin (confusable with door)
        ],
        "extra_demo": "n02932400_1857-1.png",
    },
}


def find_sketch_file(cls: str, filename: str) -> Path:
    test_path = SKETCHY_ROOT / "splitted_sketches" / "test" / "tx_000000000000" / cls / filename
    if test_path.exists():
        return test_path
    train_path = SKETCHY_ROOT / "splitted_sketches" / "train" / "tx_000000000000" / cls / filename
    if train_path.exists():
        return train_path
    raise FileNotFoundError(f"Sketch not found: {cls}/{filename}")


def build_dataset(seed: int = 42) -> None:
    for d in (GALLERY_DIR, QUERIES_DIR, DEMO_UNSEEN_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    raw_gallery: List[Tuple[str, Path]] = []
    raw_queries: List[Tuple[str, Path]] = []
    extra_demos: List[Tuple[str, Path]] = []

    for cls, spec in CURATED_SELECTION.items():
        all_photos = sorted((SKETCHY_ROOT / "photo" / "tx_000000000000" / cls).glob("*.*"))
        p_indices: List[int] = spec["photo_indices"]  # type: ignore[assignment]
        chosen_photos = [all_photos[i] for i in p_indices]
        gallery_stems = {p.stem for p in chosen_photos}

        for p in chosen_photos:
            raw_gallery.append((cls, p))

        query_files: List[str] = spec["queries"]  # type: ignore[assignment]
        q_stems = set()
        for qf in query_files:
            q_stem = Path(qf).stem.rsplit("-", 1)[0]
            assert q_stem not in gallery_stems, f"Instance overlap in {cls}: {q_stem}"
            q_stems.add(q_stem)
            raw_queries.append((cls, find_sketch_file(cls, qf)))

        extra_file = spec.get("extra_demo")
        if isinstance(extra_file, str):
            e_stem = Path(extra_file).stem.rsplit("-", 1)[0]
            if e_stem not in gallery_stems and e_stem not in q_stems:
                extra_demos.append((cls, find_sketch_file(cls, extra_file)))

    rng = random.Random(seed)
    rng.shuffle(raw_gallery)
    rng.shuffle(raw_queries)

    metadata_rows: List[Dict[str, str]] = []
    class_to_gallery_ids: Dict[str, List[str]] = {c: [] for c in CURATED_SELECTION}

    for idx, (cls, src_path) in enumerate(raw_gallery, start=1):
        img_id = f"img_{idx:03d}"
        ext = src_path.suffix.lower()
        dst_name = f"{img_id}{ext}"
        shutil.copy2(src_path, GALLERY_DIR / dst_name)
        class_to_gallery_ids[cls].append(img_id)
        metadata_rows.append({
            "id": img_id,
            "filename": dst_name,
            "role": "gallery_photo",
            "class_name": cls,
            "class_vi": CLASS_VI_MAP[cls],
            "similarity_group": SIMILARITY_GROUP_MAP[cls],
            "split2_status": "unseen" if cls in SPLIT2_UNSEEN else "seen",
            "dataset_source": "The Sketchy Database (Sangkloy et al., ACM SIGGRAPH 2016)",
            "source_instance_id": src_path.stem,
            "source_file": str(src_path.relative_to(SKETCHY_ROOT)),
        })

    ground_truth: Dict[str, Dict[str, object]] = {}
    ground_truth_simple: Dict[str, List[str]] = {}

    for idx, (cls, src_path) in enumerate(raw_queries, start=1):
        q_id = f"q_{idx:02d}"
        ext = src_path.suffix.lower()
        dst_name = f"{q_id}{ext}"
        shutil.copy2(src_path, QUERIES_DIR / dst_name)
        rel_ids = sorted(class_to_gallery_ids[cls])
        rel_files = [f"{gid}.jpg" for gid in rel_ids]
        ground_truth[dst_name] = {
            "query_id": q_id,
            "class_name": cls,
            "class_vi": CLASS_VI_MAP[cls],
            "similarity_group": SIMILARITY_GROUP_MAP[cls],
            "split2_status": "unseen" if cls in SPLIT2_UNSEEN else "seen",
            "relevant_ids": rel_ids,
            "relevant_files": rel_files,
        }
        ground_truth_simple[q_id] = rel_ids
        metadata_rows.append({
            "id": q_id,
            "filename": dst_name,
            "role": "query_sketch",
            "class_name": cls,
            "class_vi": CLASS_VI_MAP[cls],
            "similarity_group": SIMILARITY_GROUP_MAP[cls],
            "split2_status": "unseen" if cls in SPLIT2_UNSEEN else "seen",
            "dataset_source": "The Sketchy Database (Sangkloy et al., ACM SIGGRAPH 2016)",
            "source_instance_id": src_path.stem.rsplit("-", 1)[0],
            "source_file": str(src_path.relative_to(SKETCHY_ROOT)),
        })

    for idx, (cls, src_path) in enumerate(extra_demos, start=1):
        d_id = f"demo_extra_{idx:02d}"
        dst_name = f"{d_id}_{cls}{src_path.suffix.lower()}"
        shutil.copy2(src_path, DEMO_UNSEEN_DIR / dst_name)

    with open(DATA_DIR / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "application": "Sketch-Based Architectural & Landmark Image Retrieval (5 Confusable Classes)",
                "similarity_criterion": "Cùng loại công trình/chi tiết kiến trúc tương ứng với nét phác thảo đầu vào",
                "gallery_size": len(raw_gallery),
                "num_queries": len(raw_queries),
                "num_classes": len(CURATED_SELECTION),
                "queries": ground_truth,
                "simple_id_map": ground_truth_simple,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    fieldnames = [
        "id", "filename", "role", "class_name", "class_vi", "similarity_group",
        "split2_status", "dataset_source", "source_instance_id", "source_file",
    ]
    with open(DATA_DIR / "metadata.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    with open(DATA_DIR / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "gallery_count": len(raw_gallery),
                "query_count": len(raw_queries),
                "dataset_source": "The Sketchy Database (Sangkloy et al., ACM SIGGRAPH 2016)",
                "classes": [
                    {
                        "class_name": c,
                        "class_vi": CLASS_VI_MAP[c],
                        "similarity_group": SIMILARITY_GROUP_MAP[c],
                        "split2_status": "unseen" if c in SPLIT2_UNSEEN else "seen",
                        "gallery_ids": sorted(class_to_gallery_ids[c]),
                    }
                    for c in CURATED_SELECTION
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    teammate_readme = PROJECT_ROOT / "README_FOR_TEAMMATE.md"
    teammate_readme.write_text(
        """# Bộ dữ liệu CS232 TH2: 50 Ảnh Kiến Trúc (5 Lớp Tương Đồng) & 10 Truy Vấn Sketch

## Cấu trúc bộ dữ liệu
- `gallery/`: **50 ảnh chụp thực tế** (`img_001.jpg` ... `img_050.jpg`) thuộc **5 lớp kiến trúc dễ nhầm lẫn** (10 ảnh/lớp):
  - **Nhóm 1 (cao tầng / tháp nhọn):** `castle`, `skyscraper`, `church`
  - **Nhóm 2 (khung cửa / mặt tiền gỗ):** `door`, `cabin`
- `queries/`: **10 ảnh phác thảo truy vấn** (`q_01.png` ... `q_10.png`), mỗi lớp 2 truy vấn (không trùng ảnh gốc với `gallery/`).
- `ground_truth.json`: Đáp án chuẩn (`simple_id_map` và `queries`) ghi sẵn **10 ID ảnh phù hợp** trong `gallery/` cho từng query.

## Quy ước chấm điểm theo yêu cầu giảng viên
- Nếu ảnh truy vấn có mặt trong tập tìm kiếm thì **loại chính ảnh truy vấn** khỏi danh sách kết quả.
- Lưu **5 kết quả đầu (Top-5)** cho mỗi truy vấn và báo cáo **`Hit@5`** (số truy vấn có ít nhất 1 ảnh đúng trong Top-5 trên tổng số 10 truy vấn), kèm `P@5`, `R@5`, `MRR`, `mAP` và `Latency`.
- Ghi nhận **1 trường hợp hệ thống xử lý chưa tốt** (nhầm giữa `castle ↔ church ↔ skyscraper` hoặc `door ↔ cabin`) để giải thích khi demo.
""",
        encoding="utf-8",
    )

    zip_path = PROJECT_ROOT / "CS232_TH2_Dataset_50imgs_10queries.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(GALLERY_DIR.glob("*")):
            zf.write(p, arcname=f"gallery/{p.name}")
        for p in sorted(QUERIES_DIR.glob("*")):
            zf.write(p, arcname=f"queries/{p.name}")
        zf.write(DATA_DIR / "ground_truth.json", arcname="ground_truth.json")
        zf.write(DATA_DIR / "metadata.csv", arcname="metadata.csv")
        zf.write(teammate_readme, arcname="README.md")

    print(f"[DONE] Built {len(raw_gallery)} gallery photos (5 classes x 10) and {len(raw_queries)} query sketches (5 x 2).")
    print(f"[DONE] Extra demo sketches: {len(extra_demos)}")
    print(f"[DONE] Teammate bundle saved to: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_dataset(seed=42)
