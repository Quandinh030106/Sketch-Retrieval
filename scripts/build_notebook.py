#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate the CS232 TH2 Jupyter Notebook (`CS232_TH2_Image_Retrieval.ipynb`)
for the 5-Class Confusable Sketch-to-Image Retrieval dataset.
"""

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = PROJECT_ROOT / "CS232_TH2_Image_Retrieval.ipynb"


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        """# CS232 — Bài tập Hình thức 2: Hệ thống tìm ảnh tương tự từ phác thảo kiến trúc
## So sánh hai cách biểu diễn ảnh: **Canny + HOG (Handcrafted CV)** vs **Trained Asymmetric LoRA-CLIP (VLM)**

- **Nhu cầu thực tế:** Tra cứu tư liệu ảnh kiến trúc và ngoại thất (lâu đài, nhà thờ, tòa nhà chọc trời, cổng/cửa, nhà gỗ) từ bản vẽ phác thảo tay nhanh của kiến trúc sư / nhà thiết kế.
- **Tiêu chí tương tự:** Trả về các ảnh chụp thực tế **cùng loại đối tượng & tương đồng cấu trúc hình học** (tháp nhọn, mặt đứng phân tầng, vòm cửa, mái dốc) với nét phác thảo đầu vào.
- **Thiết kế 5 lớp dễ nhầm lẫn (50 ảnh kho + 10 truy vấn, từ *The Sketchy Database*):**
  - **Nhóm 1 (công trình cao/tháp):** `castle`, `skyscraper`, `church`
  - **Nhóm 2 (mặt tiền/khung gỗ):** `door`, `cabin`
  - Kiểm tra **tự loại chính ảnh truy vấn** (MD5 / filename stem) nếu xuất hiện trong kho và báo cáo **`Hit@5`** + Top-5 kết quả."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.metrics import evaluate_representation
from core.representations import CannyHOGRepresentation, LoRACLIPRepresentation

def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()

DATA_DIR = PROJECT_ROOT / "data"
with open(DATA_DIR / "ground_truth.json", "r", encoding="utf-8") as f:
    gt_data = json.load(f)

gallery_paths = sorted((DATA_DIR / "gallery").glob("*.*"))
gallery_ids = [p.stem for p in gallery_paths]
query_paths = sorted((DATA_DIR / "queries").glob("*.*"))
query_ids = [p.stem for p in query_paths]
simple_gt = gt_data["simple_id_map"]
queries_meta = gt_data["queries"]

# Kiểm tra & loại trừ tự động nếu ảnh truy vấn trùng y hệt ảnh trong kho
gallery_md5 = {p.stem: file_md5(p) for p in gallery_paths}
exclude_map = {}
for qp in query_paths:
    q_md5 = file_md5(qp)
    ex = {gid for gid, gmd5 in gallery_md5.items() if gmd5 == q_md5 or gid == qp.stem}
    if ex:
        exclude_map[qp.stem] = ex

class_list = sorted({q["class_name"] for q in queries_meta.values()})
print(f"Gallery: {len(gallery_paths)} photos | Queries: {len(query_paths)} sketches | Classes: {gt_data['num_classes']} ({class_list})")
print(f"Self-exclusion matches detected in gallery: {sum(len(v) for v in exclude_map.values())}")"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """rows = []
for q_file, q_info in sorted(queries_meta.items()):
    rows.append({
        "Query ID": q_info["query_id"],
        "Lớp (EN)": q_info["class_name"],
        "Lớp (VI)": q_info["class_vi"],
        "Split 2": q_info["split2_status"],
        "10 ID phù hợp trong Gallery": ", ".join(q_info["relevant_ids"]),
    })
pd.DataFrame(rows)"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """canny_rep = CannyHOGRepresentation()
g_canny = canny_rep.encode_gallery(gallery_paths)
with Image.open(query_paths[0]) as im0:
    _ = canny_rep.encode_query_image(im0)
t1 = time.perf_counter()
q_canny = canny_rep.encode_queries(query_paths)
canny_lat_ms = ((time.perf_counter() - t1) * 1000.0) / len(query_paths)
res_canny = evaluate_representation(
    q_canny, query_ids, g_canny, gallery_ids, simple_gt, top_k=5, exclude_gallery_ids=exclude_map
)

cache_file = PROJECT_ROOT / "cache" / "features_cache.npz"
try:
    lora_rep = LoRACLIPRepresentation(allow_hf_download=False)
    g_lora = lora_rep.encode_gallery(gallery_paths)
    with Image.open(query_paths[0]) as im0:
        _ = lora_rep.encode_query_image(im0)
    t3 = time.perf_counter()
    q_lora = lora_rep.encode_queries(query_paths)
    lora_lat_ms = ((time.perf_counter() - t3) * 1000.0) / len(query_paths)
    lora_mode = "Live Checkpoint"
except Exception:
    npz = np.load(cache_file)
    g_lora = npz["gallery_lora_clip"]
    q_lora = npz["query_lora_clip"]
    lora_lat_ms = 0.0
    lora_mode = "Offline Cache"

res_lora = evaluate_representation(
    q_lora, query_ids, g_lora, gallery_ids, simple_gt, top_k=5, exclude_gallery_ids=exclude_map
)

pd.DataFrame([
    {"Cách biểu diễn": "1. Canny + HOG (Handcrafted CV)", "Dim": 1835, "Chế độ": "Live CPU", **res_canny["summary"], "Latency (ms)": round(canny_lat_ms, 2)},
    {"Cách biểu diễn": "2. Trained Asymmetric LoRA-CLIP (VLM)", "Dim": 512, "Chế độ": lora_mode, **res_lora["summary"], "Latency (ms)": round(lora_lat_ms, 2)},
])"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """detail_rows = []
for r_c, r_l in zip(res_canny["per_query"], res_lora["per_query"]):
    qid = r_c["query_id"]
    qm = queries_meta[f"{qid}.png"]
    detail_rows.append({
        "Query": qid,
        "Lớp": f"{qm['class_name']} ({qm['split2_status']})",
        "Canny+HOG Hit@5": "HIT" if r_c["Hit@5"] > 0 else "MISS",
        "Canny+HOG Top-5": ", ".join(r_c["top_k_ids"]),
        "Canny AP (%)": r_c["AP"],
        "LoRA-CLIP Hit@5": "HIT" if r_l["Hit@5"] > 0 else "MISS",
        "LoRA-CLIP Top-5": ", ".join(r_l["top_k_ids"]),
        "LoRA AP (%)": r_l["AP"],
    })
pd.DataFrame(detail_rows)"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## Phân tích trường hợp hạn chế & trực quan hóa kết quả
- **Hạn chế ở Canny + HOG (`Hit@5 = 7/10`):** Trượt hoàn toàn Top-5 (`MISS`, `P@5 = 0%`) trên `q_04` (`church`), `q_08` (`door` vòm nhọn), và `q_09` (`castle`) do nhiễu nền (cây xanh, mây, gạch đá) và chỉ ghép hướng gradient cục bộ (nhầm cửa vòm nhọn thành tháp nhà thờ / nhà cao tầng).
- **Hạn chế còn tồn tại ở Trained Asymmetric LoRA-CLIP (`q_08` `door`, `AP = 38.94%`, `P@5 = 40%`):** Dù đạt `Hit@5 = 10/10` trên toàn bộ 10 truy vấn, ở `q_08` (cửa vòm Gothic, lớp **unseen** trong Split 2), Top-5 trả đúng `#1 img_011`, `#2 img_042` nhưng `#3-#5` bị nhầm sang các nhà thờ đá (`img_007`, `img_027`, `img_001` — lớp **seen**) vì cả hai đều chia sẻ cấu trúc vòm nhọn & chất liệu đá cổ; ngược lại ảnh `img_011` (cửa gỗ dưới vòm đá nhà thờ) cũng xuất hiện làm nhiễu ở `#2` của `q_04` (`church`) và `#3` của `q_09` (`castle`)."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """viz_paths = [
    PROJECT_ROOT / "outputs" / "comparison_chart.png",
    PROJECT_ROOT / "outputs" / "per_query_ap_chart.png",
    PROJECT_ROOT / "outputs" / "canny_vs_sketch_viz.png",
    PROJECT_ROOT / "outputs" / "top5_grids" / "q_08.png",
]
for img_path in viz_paths:
    if img_path.exists():
        plt.figure(figsize=(13, 5.5))
        plt.imshow(Image.open(img_path))
        plt.axis("off")
        plt.show()"""
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    nbf.write(nb, str(OUT_NB))
    print(f"[DONE] Saved notebook to {OUT_NB}")


if __name__ == "__main__":
    build_notebook()
