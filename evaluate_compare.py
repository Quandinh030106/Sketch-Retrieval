#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate and compare Pair 1 image representations for CS232 TH2
(50 Gallery Photos + 10 Query Sketches across 5 confusable architectural classes):

  - Representation 1 (Handcrafted CV): Canny + HOG (1835-D)
  - Representation 2 (VLM Domain-Adapted): Trained Asymmetric LoRA-CLIP (512-D)

Implements self-exclusion if a query image matches any gallery image,
saves Top-5 retrieved IDs per query, and reports Hit@5 (count/10 & %).
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.metrics import evaluate_representation
from core.representations import (
    BaseRepresentation,
    CannyHOGRepresentation,
    LoRACLIPRepresentation,
)


def _file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_dataset(data_dir: Path):
    gallery_dir = data_dir / "gallery"
    queries_dir = data_dir / "queries"
    gt_path = data_dir / "ground_truth.json"
    meta_path = data_dir / "metadata.csv"

    with open(gt_path, "r", encoding="utf-8") as f:
        gt_json = json.load(f)

    simple_gt: Dict[str, List[str]] = gt_json["simple_id_map"]
    queries_meta = gt_json["queries"]

    gallery_meta: Dict[str, Dict[str, str]] = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                gallery_meta[row["id"]] = row

    gallery_paths = sorted(gallery_dir.glob("*.*"))
    gallery_ids = [p.stem for p in gallery_paths]
    query_paths = sorted(queries_dir.glob("*.*"))
    query_ids = [p.stem for p in query_paths]

    # Build self-exclusion map (if any query image file matches a gallery image byte-for-byte)
    g_hashes = {_file_md5(p): p.stem for p in gallery_paths}
    exclude_map: Dict[str, Set[str]] = {}
    for qp in query_paths:
        qh = _file_md5(qp)
        if qh in g_hashes:
            exclude_map[qp.stem] = {g_hashes[qh]}

    return (
        gallery_paths,
        gallery_ids,
        query_paths,
        query_ids,
        simple_gt,
        queries_meta,
        gallery_meta,
        exclude_map,
    )


def plot_summary_chart(results_by_rep: Dict[str, Dict[str, object]], out_path: Path) -> None:
    metrics_keys = ["Hit@5", "P@1", "P@3", "P@5", "R@5", "MRR", "mAP"]
    rep_keys = list(results_by_rep.keys())
    rep_labels = [results_by_rep[k]["display_name"] for k in rep_keys]

    x = np.arange(len(metrics_keys))
    width = 0.72 / max(len(rep_keys), 1)
    colors = ["#F59E0B", "#10B981"]

    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    for i, r_key in enumerate(rep_keys):
        vals = [results_by_rep[r_key]["summary"][m] for m in metrics_keys]
        offset = (i - (len(rep_keys) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=rep_labels[i],
            color=colors[i % len(colors)],
            edgecolor="#0F172A",
            linewidth=0.7,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.4,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    ax.set_ylabel("Tỉ lệ chính xác (%)", fontsize=11, fontweight="bold")
    ax.set_title("So sánh 2 cách biểu diễn ảnh trên 50 ảnh / 10 truy vấn (5 lớp tương đồng)", fontsize=13, fontweight="bold", pad=34)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_keys, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(rep_keys),
        frameon=True,
        fontsize=9.5,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_query_ap_chart(
    results_by_rep: Dict[str, Dict[str, object]],
    queries_meta: Dict[str, Dict[str, object]],
    out_path: Path,
) -> None:
    rep_keys = list(results_by_rep.keys())
    first_rows = results_by_rep[rep_keys[0]]["per_query"]
    q_labels = []
    for r in first_rows:
        qm = queries_meta.get(f"{r['query_id']}.png", {})
        cls_name = qm.get("class_name", "")
        tag = "*" if qm.get("split2_status") == "unseen" else ""
        q_labels.append(f"{r['query_id']}\n{cls_name}{tag}")

    x = np.arange(len(q_labels))
    width = 0.72 / max(len(rep_keys), 1)
    colors = ["#F59E0B", "#10B981"]

    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    for i, r_key in enumerate(rep_keys):
        vals = [row["AP"] for row in results_by_rep[r_key]["per_query"]]
        offset = (i - (len(rep_keys) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=results_by_rep[r_key]["display_name"],
            color=colors[i % len(colors)],
            edgecolor="#0F172A",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_ylabel("Average Precision (%)", fontsize=11, fontweight="bold")
    ax.set_title("Average Precision (AP%) theo từng truy vấn (* = Unseen Split 2)", fontsize=13, fontweight="bold", pad=32)
    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(rep_keys),
        frameon=True,
        fontsize=9.5,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_canny_vs_sketch_viz(
    queries_dir: Path,
    results_by_rep: Dict[str, Dict[str, object]],
    queries_meta: Dict[str, Dict[str, object]],
    gallery_path_map: Dict[str, Path],
    out_path: Path,
) -> None:
    """Visualize edge extraction on the best vs hardest Canny+HOG query."""
    canny_rep = CannyHOGRepresentation()
    canny_rows = sorted(results_by_rep["canny_hog"]["per_query"], key=lambda r: r["AP"], reverse=True)
    best_row, worst_row = canny_rows[0], canny_rows[-1]

    examples = []
    for label, row in [("Tốt nhất cho Canny+HOG", best_row), ("Khó nhất cho Canny+HOG", worst_row)]:
        q_file = f"{row['query_id']}.png"
        qm = queries_meta[q_file]
        gid = row["relevant_ids"][0]
        examples.append((q_file, gid, qm["class_name"], row["AP"], label))

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))
    for row_idx, (q_file, g_id, cls_name, ap_val, tag) in enumerate(examples):
        with Image.open(queries_dir / q_file) as qim, Image.open(gallery_path_map[g_id]) as gim:
            q_rgb = qim.convert("RGB")
            g_rgb = gim.convert("RGB")
            sketch_edges = canny_rep._tight_crop_sketch(q_rgb, 128)
            photo_edges = canny_rep._photo_to_canny(g_rgb, 128)

        panels = [
            (q_rgb, f"Query {q_file.replace('.png', '')} ({cls_name})"),
            (sketch_edges, "Sketch sau Tight-Crop & Đảo cực"),
            (g_rgb, f"Ảnh mẫu kho ({g_id})"),
            (photo_edges, f"Auto-Canny (AP={ap_val:.1f}%)"),
        ]
        for col_idx, (img_obj, sub) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if isinstance(img_obj, np.ndarray) and img_obj.ndim == 2:
                ax.imshow(img_obj, cmap="gray")
            else:
                ax.imshow(img_obj)
            ax.set_title(sub, fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        axes[row_idx, 0].set_ylabel(
            tag,
            fontsize=10,
            fontweight="bold",
            color="#15803D" if row_idx == 0 else "#B91C1C",
        )

    fig.suptitle(
        "Cơ chế Canny + HOG: Ảnh hưởng của nền & hình dáng tương đồng",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_showcase(
    queries_dir: Path,
    queries_meta: Dict[str, Dict[str, object]],
    gallery_path_map: Dict[str, Path],
    out_path: Path,
) -> None:
    q_items = sorted(queries_meta.items(), key=lambda kv: kv[0])
    fig, axes = plt.subplots(len(q_items), 11, figsize=(16.5, 14.5))

    for r_idx, (q_file, q_info) in enumerate(q_items):
        with Image.open(queries_dir / q_file) as qim:
            axes[r_idx, 0].imshow(qim.convert("RGB"))
        tag = "*" if q_info.get("split2_status") == "unseen" else ""
        axes[r_idx, 0].set_title(
            f"{q_info['query_id']}: {q_info['class_name']}{tag}",
            fontsize=8,
            fontweight="bold",
            color="#1D4ED8",
        )
        for spine in axes[r_idx, 0].spines.values():
            spine.set_edgecolor("#2563EB")
            spine.set_linewidth(2.0)
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])

        for c_idx, gid in enumerate(q_info["relevant_ids"], start=1):
            with Image.open(gallery_path_map[gid]) as gim:
                axes[r_idx, c_idx].imshow(gim.convert("RGB"))
            axes[r_idx, c_idx].set_title(gid, fontsize=7, color="#334155")
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "Bộ dữ liệu CS232 TH2 (5 lớp kiến trúc dễ nhầm lẫn): 10 Truy vấn (trái) & 10 Ảnh Kho/lớp (phải)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=115, bbox_inches="tight")
    plt.close(fig)


def plot_top5_comparison_grid(
    q_path: Path,
    q_id: str,
    q_info: Dict[str, object],
    rep_rows: List[tuple],
    gallery_path_map: Dict[str, Path],
    gallery_meta: Dict[str, Dict[str, str]],
    out_path: Path,
) -> None:
    n_rows = len(rep_rows)
    fig, axes = plt.subplots(n_rows, 6, figsize=(15, 3.1 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    q_im = Image.open(q_path).convert("RGB")
    cls_label = f"{q_info.get('class_name', '')} ({q_info.get('class_vi', '')})"

    for r_idx, (rep_name, q_entry) in enumerate(rep_rows):
        ax_q = axes[r_idx, 0]
        ax_q.imshow(q_im)
        hit_tag = "HIT" if q_entry["Hit@5"] > 0 else "MISS"
        ax_q.set_title(
            f"{q_id}: {cls_label}\n[{rep_name}]\nHit@5={hit_tag} | P@5={q_entry['P@5']:.0f}% | AP={q_entry['AP']:.1f}%",
            fontsize=8.3,
            fontweight="bold",
        )
        ax_q.axis("off")

        for k_idx in range(5):
            ax = axes[r_idx, k_idx + 1]
            gid = q_entry["top_k_ids"][k_idx]
            score = q_entry["top_k_scores"][k_idx]
            hit = q_entry["top_k_hits"][k_idx]
            g_cls = gallery_meta.get(gid, {}).get("class_name", "")

            with Image.open(gallery_path_map[gid]) as gim:
                ax.imshow(gim.convert("RGB"))

            color = "#16A34A" if hit else "#DC2626"
            tag = "MATCH" if hit else "MISS"
            ax.set_title(f"#{k_idx+1} {gid} ({tag})\n{g_cls} | {score:.3f}", fontsize=8, color=color, fontweight="bold")
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3.0)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Pair 1 representations on 5 confusable architecture classes")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--use-cache", action="store_true", help="Evaluate using cache/features_cache.npz")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    outputs_dir = PROJECT_ROOT / "outputs"
    cache_dir = PROJECT_ROOT / "cache"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "features_cache.npz"

    (
        gallery_paths,
        gallery_ids,
        query_paths,
        query_ids,
        simple_gt,
        queries_meta,
        gallery_meta,
        exclude_map,
    ) = load_dataset(data_dir)
    gallery_path_map = dict(zip(gallery_ids, gallery_paths))

    print("=" * 90)
    print(f"CS232 TH2 BENCHMARK (5 CONFUSABLE CLASSES) | Gallery: {len(gallery_paths)} | Queries: {len(query_paths)}")
    print("=" * 90)

    results_by_rep: Dict[str, Dict[str, object]] = {}
    cache_payload: Dict[str, np.ndarray] = {
        "gallery_ids": np.array(gallery_ids),
        "query_ids": np.array(query_ids),
    }

    if args.use_cache and cache_file.exists():
        print(f"[CACHE] Loading precomputed vectors from {cache_file}...")
        npz = np.load(cache_file)
        prev_bench = {}
        if (outputs_dir / "benchmark_comparison.json").exists():
            with open(outputs_dir / "benchmark_comparison.json", "r", encoding="utf-8") as f:
                prev_bench = json.load(f).get("representations", {})
        cached_specs = [
            ("canny_hog", "Canny + HOG (Handcrafted CV)", "Handcrafted Edge & Gradient", 1835, 13.0),
            ("lora_clip", "Trained Asymmetric LoRA-CLIP (VLM)", "Deep VLM Domain-Adapted", 512, 40.0),
        ]
        for r_key, disp, cat, dim, ref_ms in cached_specs:
            g_feats = npz[f"gallery_{r_key}"]
            q_feats = npz[f"query_{r_key}"]
            t0 = time.perf_counter()
            eval_res = evaluate_representation(
                q_feats, query_ids, g_feats, gallery_ids, simple_gt, top_k=5, exclude_gallery_ids=exclude_map
            )
            search_ms = (time.perf_counter() - t0) * 1000.0
            summary = eval_res["summary"]
            prev_s = prev_bench.get(r_key, {}).get("summary", {})
            summary["gallery_index_ms"] = prev_s.get("gallery_index_ms", 0.0)
            summary["avg_query_ms"] = prev_s.get("avg_query_ms", ref_ms)
            summary["cache_search_ms"] = round(search_ms, 2)
            results_by_rep[r_key] = {
                "key": r_key,
                "display_name": disp,
                "category": cat,
                "description": "Loaded from offline cache",
                "feature_dim": dim,
                "summary": summary,
                "per_query": eval_res["per_query"],
            }
            print(
                f"  [{disp}] Hit@5={summary['Hit@5_str']} ({summary['Hit@5']:.1f}%) | "
                f"P@5={summary['P@5']:.2f}% | mAP={summary['mAP']:.2f}%"
            )
    else:
        ckpt_path: Optional[Path] = Path(args.checkpoint) if args.checkpoint else None
        extractors: List[BaseRepresentation] = [
            CannyHOGRepresentation(),
            LoRACLIPRepresentation(
                checkpoint_path=ckpt_path,
                display_name_override="Trained Asymmetric LoRA-CLIP (VLM)",
            ),
        ]
        for rep in extractors:
            print(f"\n[RUN] {rep.display_name} ({rep.category}, dim={rep.feature_dim})...")
            t0 = time.perf_counter()
            g_feats = rep.encode_gallery(gallery_paths)
            g_ms = (time.perf_counter() - t0) * 1000.0

            with Image.open(query_paths[0]) as im0:
                _ = rep.encode_query_image(im0)

            t1 = time.perf_counter()
            q_feats = rep.encode_queries(query_paths)
            q_norm = q_feats / (np.linalg.norm(q_feats, axis=1, keepdims=True) + 1e-8)
            g_norm = g_feats / (np.linalg.norm(g_feats, axis=1, keepdims=True) + 1e-8)
            _ = q_norm @ g_norm.T
            avg_query_ms = ((time.perf_counter() - t1) * 1000.0) / max(len(query_paths), 1)

            eval_res = evaluate_representation(
                query_feats=q_feats,
                query_ids=query_ids,
                gallery_feats=g_feats,
                gallery_ids=gallery_ids,
                ground_truth=simple_gt,
                top_k=5,
                exclude_gallery_ids=exclude_map,
            )
            summary = eval_res["summary"]
            summary["gallery_index_ms"] = round(g_ms, 2)
            summary["avg_query_ms"] = round(avg_query_ms, 2)

            results_by_rep[rep.key] = {
                "key": rep.key,
                "display_name": rep.display_name,
                "category": rep.category,
                "description": rep.description,
                "feature_dim": rep.feature_dim,
                "summary": summary,
                "per_query": eval_res["per_query"],
            }
            cache_payload[f"gallery_{rep.key}"] = g_feats
            cache_payload[f"query_{rep.key}"] = q_feats

            print(
                f"  -> Hit@5={summary['Hit@5_str']} ({summary['Hit@5']:.1f}%) | "
                f"P@1={summary['P@1']:6.2f}% | P@3={summary['P@3']:6.2f}% | "
                f"P@5={summary['P@5']:6.2f}% | R@5={summary['R@5']:6.2f}% | "
                f"MRR={summary['MRR']:6.2f}% | mAP={summary['mAP']:6.2f}% | "
                f"Latency={summary['avg_query_ms']:.2f} ms/query"
            )

        np.savez_compressed(cache_file, **cache_payload)
        np.savez_compressed(
            cache_dir / "gallery_features.npz",
            **{k: v for k, v in cache_payload.items() if k.startswith("gallery_")},
        )

    report = {
        "dataset": {
            "gallery_size": len(gallery_paths),
            "num_queries": len(query_paths),
            "num_classes": len({m["class_name"] for m in queries_meta.values()}),
            "classes": sorted({m["class_name"] for m in queries_meta.values()}),
        },
        "representations": results_by_rep,
    }
    with open(outputs_dir / "benchmark_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_path = outputs_dir / "per_query_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "representation", "query_id", "class_name", "split2_status",
            "Hit@5", "P@1", "P@3", "P@5", "R@5", "MRR", "AP",
            "top_5_ids", "top_5_hits", "top_5_scores", "relevant_ids",
        ])
        for r_data in results_by_rep.values():
            for q_row in r_data["per_query"]:
                qm = queries_meta.get(f"{q_row['query_id']}.png", {})
                writer.writerow([
                    r_data["display_name"],
                    q_row["query_id"],
                    qm.get("class_name", ""),
                    qm.get("split2_status", ""),
                    q_row["Hit@5"],
                    q_row["P@1"],
                    q_row["P@3"],
                    q_row["P@5"],
                    q_row["R@5"],
                    q_row["MRR"],
                    q_row["AP"],
                    "|".join(q_row["top_k_ids"]),
                    "|".join("1" if h else "0" for h in q_row["top_k_hits"]),
                    "|".join(str(s) for s in q_row["top_k_scores"]),
                    "|".join(q_row["relevant_ids"]),
                ])

    plot_summary_chart(results_by_rep, outputs_dir / "comparison_chart.png")
    plot_per_query_ap_chart(results_by_rep, queries_meta, outputs_dir / "per_query_ap_chart.png")
    plot_canny_vs_sketch_viz(data_dir / "queries", results_by_rep, queries_meta, gallery_path_map, outputs_dir / "canny_vs_sketch_viz.png")
    plot_dataset_showcase(data_dir / "queries", queries_meta, gallery_path_map, outputs_dir / "dataset_showcase.png")

    grids_dir = outputs_dir / "top5_grids"
    rep_order = list(results_by_rep.keys())
    for q_idx, (q_path, q_id) in enumerate(zip(query_paths, query_ids)):
        q_info = queries_meta.get(q_path.name, {})
        rep_rows = [
            (results_by_rep[rk]["display_name"], results_by_rep[rk]["per_query"][q_idx])
            for rk in rep_order
        ]
        plot_top5_comparison_grid(
            q_path=q_path,
            q_id=q_id,
            q_info=q_info,
            rep_rows=rep_rows,
            gallery_path_map=gallery_path_map,
            gallery_meta=gallery_meta,
            out_path=grids_dir / f"{q_id}.png",
        )

    print("\n" + "=" * 90)
    print(f"[SAVED] JSON Report   : {outputs_dir / 'benchmark_comparison.json'}")
    print(f"[SAVED] CSV Table     : {csv_path}")
    print(f"[SAVED] Charts & Grids: {outputs_dir}")
    print("=" * 90)


if __name__ == "__main__":
    main()
