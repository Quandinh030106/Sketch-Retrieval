#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive Demo App for CS232 TH2:
  - Representation 1 (Handcrafted CV): Canny + HOG
  - Representation 2 (VLM Domain-Adapted): Trained Asymmetric LoRA-CLIP

Includes self-exclusion if the query image exists inside the 50-image gallery
and displays Hit@5 alongside Top-5 results.
"""

import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from PIL import Image

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.representations import (
    BaseRepresentation,
    CannyHOGRepresentation,
    LoRACLIPRepresentation,
)

DATA_DIR = PROJECT_ROOT / "data"
GALLERY_DIR = DATA_DIR / "gallery"
QUERIES_DIR = DATA_DIR / "queries"
DEMO_UNSEEN_DIR = DATA_DIR / "demo_unseen_queries"
CACHE_PATH = PROJECT_ROOT / "cache" / "features_cache.npz"
BENCHMARK_JSON = PROJECT_ROOT / "outputs" / "benchmark_comparison.json"

with open(DATA_DIR / "ground_truth.json", "r", encoding="utf-8") as f:
    GT_DATA = json.load(f)

GALLERY_PATHS = sorted(GALLERY_DIR.glob("*.*"))
GALLERY_IDS = [p.stem for p in GALLERY_PATHS]
GALLERY_PATH_MAP = dict(zip(GALLERY_IDS, GALLERY_PATHS))
GALLERY_HASH_MAP = {hashlib.md5(p.read_bytes()).hexdigest(): p.stem for p in GALLERY_PATHS}

GALLERY_META: Dict[str, Dict[str, str]] = {}
meta_csv = DATA_DIR / "metadata.csv"
if meta_csv.exists():
    with open(meta_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            GALLERY_META[row["id"]] = row

QUERY_CHOICES: List[Tuple[str, str]] = []
for q_file, q_info in sorted(GT_DATA["queries"].items()):
    tag = " [Unseen]" if q_info.get("split2_status") == "unseen" else ""
    label = f"{q_info['query_id']} — {q_info['class_name']} ({q_info['class_vi']}){tag}"
    QUERY_CHOICES.append((label, str(QUERIES_DIR / q_file)))

for p in sorted(DEMO_UNSEEN_DIR.glob("*.*")):
    QUERY_CHOICES.append((f"[Demo mới ngoài tập test] {p.stem}", str(p)))


def _init_representations() -> Tuple[Dict[str, BaseRepresentation], Optional[str]]:
    reps: Dict[str, BaseRepresentation] = {}
    canny = CannyHOGRepresentation()
    reps[canny.display_name] = canny

    load_warning: Optional[str] = None
    try:
        lora = LoRACLIPRepresentation(
            allow_hf_download=True,
            display_name_override="Trained Asymmetric LoRA-CLIP (VLM)",
        )
        reps[lora.display_name] = lora
    except Exception as exc:
        load_warning = f"Chưa nạp được checkpoint LoRA-CLIP ({exc})."
    return reps, load_warning


REPS, LOAD_WARNING = _init_representations()
REP_NAMES: List[str] = list(REPS.keys())

GALLERY_FEATS: Dict[str, np.ndarray] = {}
cached_npz = np.load(CACHE_PATH) if CACHE_PATH.exists() else None
for r_name, rep in REPS.items():
    cache_key = f"gallery_{rep.key}"
    if cached_npz is not None and cache_key in cached_npz:
        GALLERY_FEATS[r_name] = cached_npz[cache_key].astype(np.float32)
    else:
        GALLERY_FEATS[r_name] = rep.encode_gallery(GALLERY_PATHS)


def _pil_md5(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()


GALLERY_PIL_HASH_MAP: Dict[str, str] = {}
for gid, gp in GALLERY_PATH_MAP.items():
    with Image.open(gp) as gim:
        GALLERY_PIL_HASH_MAP[_pil_md5(gim)] = gid


def _extract_pil(
    sketchpad_val: Any,
    upload_val: Any,
    preset_path: Optional[str],
) -> Tuple[Optional[Image.Image], Optional[str], Set[str]]:
    excluded: Set[str] = set()
    if upload_val is not None:
        if isinstance(upload_val, (str, Path)) and Path(upload_val).exists():
            up = Path(upload_val)
            raw_md5 = hashlib.md5(up.read_bytes()).hexdigest()
            if raw_md5 in GALLERY_HASH_MAP:
                excluded.add(GALLERY_HASH_MAP[raw_md5])
            pil = Image.open(up).convert("RGB")
        else:
            pil = upload_val.convert("RGB") if isinstance(upload_val, Image.Image) else Image.fromarray(upload_val).convert("RGB")
        pm = _pil_md5(pil)
        if pm in GALLERY_PIL_HASH_MAP:
            excluded.add(GALLERY_PIL_HASH_MAP[pm])
        return pil, None, excluded

    if isinstance(sketchpad_val, dict):
        img = sketchpad_val.get("composite") or sketchpad_val.get("image")
        if img is not None:
            pil = img if isinstance(img, Image.Image) else Image.fromarray(img)
            arr = np.array(pil.convert("L"))
            if float((arr < 245).mean()) > 0.002:
                return pil, None, excluded
    elif isinstance(sketchpad_val, Image.Image):
        arr = np.array(sketchpad_val.convert("L"))
        if float((arr < 245).mean()) > 0.002:
            return sketchpad_val, None, excluded

    if preset_path and Path(preset_path).exists():
        p = Path(preset_path)
        raw_md5 = hashlib.md5(p.read_bytes()).hexdigest()
        if raw_md5 in GALLERY_HASH_MAP:
            excluded.add(GALLERY_HASH_MAP[raw_md5])
        excluded.add(p.stem)
        return Image.open(p).convert("RGB"), p.stem, excluded

    return None, None, excluded


def _run_single_rep(
    rep_name: str,
    query_pil: Image.Image,
    relevant_ids: Optional[List[str]],
    excluded_ids: Set[str],
    top_k: int = 5,
) -> Tuple[str, List[Tuple[str, str]]]:
    if rep_name not in REPS:
        return f"**{rep_name}** chưa sẵn sàng.", []

    rep = REPS[rep_name]
    g_feats = GALLERY_FEATS[rep_name]

    t0 = time.perf_counter()
    q_vec = rep.encode_query_image(query_pil).reshape(1, -1)
    q_vec = q_vec / (np.linalg.norm(q_vec, axis=1, keepdims=True) + 1e-8)
    sims = (q_vec @ g_feats.T).squeeze(0)
    order = [int(i) for i in np.argsort(-sims) if GALLERY_IDS[int(i)] not in excluded_ids][:top_k]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    rel_set = set(relevant_ids) if relevant_ids else None
    gallery_items: List[Tuple[str, str]] = []
    hits = 0
    for rank, idx in enumerate(order, start=1):
        gid = GALLERY_IDS[idx]
        score = float(sims[idx])
        cls_name = GALLERY_META.get(gid, {}).get("class_name", "")
        cls_vi = GALLERY_META.get(gid, {}).get("class_vi", "")
        tag = ""
        if rel_set is not None:
            is_hit = gid in rel_set
            if is_hit:
                hits += 1
            tag = " [MATCH]" if is_hit else " [MISS]"
        caption = f"#{rank} {gid}{tag} | {cls_name} ({cls_vi}) | cos={score:.3f}"
        gallery_items.append((str(GALLERY_PATH_MAP[gid]), caption))

    status_md = f"**{rep_name}** | Latency: **{latency_ms:.2f} ms**"
    if rel_set is not None:
        hit_flag = "HIT (1/1)" if hits >= 1 else "MISS (0/1)"
        status_md += f" | Hit@{top_k}: **{hit_flag}** | Đúng trong Top-{top_k}: **{hits}/{top_k}**"
    return status_md, gallery_items


def compare_two_representations(sketchpad_val, upload_val, preset_path, rep_a_name, rep_b_name, top_k):
    query_pil, q_stem, excluded_ids = _extract_pil(sketchpad_val, upload_val, preset_path)
    if query_pil is None:
        msg = "Chưa có ảnh truy vấn — hãy vẽ trên bảng, tải ảnh lên hoặc chọn một truy vấn mẫu."
        return msg, msg, [], msg, []

    relevant_ids = GT_DATA["simple_id_map"].get(q_stem) if q_stem else None
    if q_stem and f"{q_stem}.png" in GT_DATA["queries"]:
        qm = GT_DATA["queries"][f"{q_stem}.png"]
        gt_info = (
            f"Query: **{q_stem}** — Nhãn chuẩn: **{qm['class_name']} ({qm['class_vi']})** "
            f"[{qm['split2_status'].upper()}] | Đáp án chuẩn ({len(qm['relevant_ids'])} ảnh): `{', '.join(qm['relevant_ids'])}`"
        )
    elif q_stem:
        gt_info = f"Query mẫu ngoài tập chuẩn (Demo tại lớp): **{q_stem}**"
    else:
        gt_info = "Query đầu vào mới (vẽ tay / upload trực tiếp)"

    info_a, gal_a = _run_single_rep(rep_a_name, query_pil, relevant_ids, excluded_ids, int(top_k))
    info_b, gal_b = _run_single_rep(rep_b_name, query_pil, relevant_ids, excluded_ids, int(top_k))
    return gt_info, info_a, gal_a, info_b, gal_b


def load_benchmark_markdown() -> str:
    if not BENCHMARK_JSON.exists():
        return "*Chưa có file `outputs/benchmark_comparison.json`. Hãy chạy `python evaluate_compare.py`.*"
    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    lines = [
        "| Cách biểu diễn ảnh | Nhóm | Dim | Hit@5 | P@1 | P@3 | P@5 | R@5 | MRR | mAP | Latency |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in data["representations"].values():
        s = r["summary"]
        hit5_disp = f"**{s.get('Hit@5_str', '')}** ({s.get('Hit@5', 0):.0f}%)"
        lines.append(
            f"| **{r['display_name']}** | {r['category']} | {r['feature_dim']} | {hit5_disp} | "
            f"{s['P@1']}% | {s['P@3']}% | {s['P@5']}% | {s['R@5']}% | {s['MRR']}% | **{s['mAP']}%** | {s['avg_query_ms']} ms |"
        )
    return "\n".join(lines)


CUSTOM_CSS = ".gradio-container { max-width: 1320px !important; }"

with gr.Blocks(analytics_enabled=False, title="CS232 TH2 — So sánh Canny+HOG vs LoRA-CLIP (VLM)") as demo:
    gr.Markdown(
        """
        # CS232 — Hệ Thống Tìm Ảnh Tương Tự Từ Phác Thảo (5 Lớp Kiến Trúc Tương Đồng)
        **Ứng dụng:** Tìm kiếm ảnh công trình & chi tiết kiến trúc (`castle`, `skyscraper`, `church`, `door`, `cabin` — **50 ảnh kho**, **10 truy vấn chuẩn**).
        **Hai cách biểu diễn:** (1) **Canny + HOG** *(Handcrafted CV)* vs (2) **Trained Asymmetric LoRA-CLIP (VLM)** *(CLIP ViT-B/32)*.
        """
    )
    if LOAD_WARNING:
        gr.Markdown(f"> **Lưu ý:** {LOAD_WARNING}")

    with gr.Row():
        with gr.Column(scale=4):
            preset_dd = gr.Dropdown(
                choices=QUERY_CHOICES,
                value=QUERY_CHOICES[0][1] if QUERY_CHOICES else None,
                label="1. Chọn truy vấn mẫu (hoặc ảnh dự phòng)",
            )
            upload_img = gr.Image(type="filepath", label="2. Hoặc tải ảnh phác thảo mới", sources=["upload"])
            sketchpad = gr.Sketchpad(
                type="pil",
                label="3. Hoặc vẽ trực tiếp (demo tại lớp)",
                brush=gr.Brush(colors=["#000000", "#FFFFFF"], default_size=6),
                layers=False,
                canvas_size=(256, 256),
            )

        with gr.Column(scale=8):
            with gr.Row():
                rep_a_dd = gr.Dropdown(
                    choices=REP_NAMES,
                    value=REP_NAMES[0],
                    label="Cách biểu diễn 1 (Handcrafted)",
                )
                rep_b_dd = gr.Dropdown(
                    choices=REP_NAMES,
                    value=REP_NAMES[-1],
                    label="Cách biểu diễn 2 (VLM LoRA-CLIP)",
                )
                topk_slider = gr.Slider(minimum=1, maximum=10, step=1, value=5, label="Top-K")

            run_btn = gr.Button("Chạy truy xuất & So sánh song song", variant="primary")
            gt_banner = gr.Markdown("Chọn truy vấn hoặc vẽ nét để bắt đầu.")

            info_a_md = gr.Markdown("### Kết quả Cách biểu diễn 1")
            gal_a_out = gr.Gallery(label="Top-K — Cách biểu diễn 1", columns=5, rows=1, height="auto")

            info_b_md = gr.Markdown("### Kết quả Cách biểu diễn 2")
            gal_b_out = gr.Gallery(label="Top-K — Cách biểu diễn 2", columns=5, rows=1, height="auto")

    gr.Markdown("### Kết quả định lượng trên tập 50 ảnh / 10 truy vấn")
    gr.Markdown(load_benchmark_markdown())

    run_btn.click(
        fn=compare_two_representations,
        inputs=[sketchpad, upload_img, preset_dd, rep_a_dd, rep_b_dd, topk_slider],
        outputs=[gt_banner, info_a_md, gal_a_out, info_b_md, gal_b_out],
    )
    preset_dd.change(
        fn=compare_two_representations,
        inputs=[sketchpad, upload_img, preset_dd, rep_a_dd, rep_b_dd, topk_slider],
        outputs=[gt_banner, info_a_md, gal_a_out, info_b_md, gal_b_out],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CUSTOM_CSS)
