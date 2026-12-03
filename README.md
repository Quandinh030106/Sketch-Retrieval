# CS232 — Bài tập Hình thức 2: Hệ thống tìm ảnh kiến trúc từ bản vẽ phác thảo (Sketch-to-Image Retrieval)

- **Môn học:** CS232 — Tính toán Đa phương tiện (UIT)
- **Thành viên nhóm:** Đinh Phạm Anh Quân, Đinh Mạnh Hùng
- **Đăng ký nhóm:** https://courses.uit.edu.vn/mod/data/view.php?id=26157
- **Định hướng VLM baseline:** Dựa theo `https://github.com/Hungquan5/retrievalBaseline` (chỉ sử dụng nhánh VLM — CLIP ViT-B/32 tinh chỉnh LoRA cho truy hồi phác thảo, không cần OCR/ASR/Object Detection).

---

## 1. Nhu cầu thực tế & Tiêu chí tương tự

- **Nhu cầu thực tế:** Hỗ trợ kiến trúc sư, sinh viên thiết kế hoặc biên tập viên tra cứu nhanh ảnh chụp công trình kiến trúc thực tế từ bản vẽ phác thảo tay sơ bộ (Sketch-Based Image Retrieval).
- **Tiêu chí tương tự:** Một ảnh trong tập tìm kiếm được xem là **phù hợp** nếu thuộc **cùng loại công trình / chi tiết kiến trúc** với phác thảo truy vấn và tương ứng cấu trúc hình dáng chính (khung tháp, mái vòm, mặt đứng phân tầng, cánh cửa).
- **Cơ chế tự loại ảnh truy vấn:** Khi đánh giá hoặc chạy demo (`core/metrics.py`, `evaluate_compare.py`, `demo_app.py`), hệ thống kiểm tra MD5 và ID file để **tự động loại chính ảnh truy vấn** khỏi danh sách Top-5 nếu ảnh đó nằm trong tập 50 ảnh tìm kiếm.

---

## 2. Bộ dữ liệu 50 ảnh tìm kiếm & 10 truy vấn

- **Nguồn dữ liệu:** Trích từ **The Sketchy Database** (Sangkloy et al., ACM SIGGRAPH 2016), phân chia ảnh chụp & nét vẽ theo cấu trúc dự án `Sketch-to-Image Retrieval` (Split 2). Chi tiết từng file lưu trong [`data/metadata.csv`](data/metadata.csv), [`data/dataset_info.json`](data/dataset_info.json) và [`data/ground_truth.json`](data/ground_truth.json).
- **Thiết kế 5 lớp dễ gây nhầm lẫn (10 ảnh kho/lớp = 50 ảnh `img_001.jpg`..`img_050.jpg`; 2 truy vấn/lớp = 10 truy vấn `q_01.png`..`q_10.png`):**
  - **Nhóm 1 (Công trình cao / tháp dễ nhầm qua nét vẽ):** `castle` (Seen), `skyscraper` (Unseen), `church` (Seen).
  - **Nhóm 2 (Khung cửa & mặt tiền gỗ dễ nhầm qua nét vẽ):** `door` (Unseen), `cabin` (Unseen).
- **Không rò rỉ dữ liệu:** 10 ảnh phác thảo `q_01..q_10` lấy từ tập `test` và không trùng `source_instance_id` với bất kỳ ảnh nào trong 50 ảnh kho.
- **Bộ ảnh thử nghiệm thêm tại lớp:** `data/demo_unseen_queries/` gồm 4 ảnh phác thảo dự phòng (`demo_extra_01_skyscraper.png`..`demo_extra_04_cabin.png`) dùng cho phần 1–2 phút demo trực tiếp.

---

## 3. Hai cách biểu diễn ảnh được so sánh

| Phương pháp | Thành phần trích xuất | Số chiều | Bản chất |
| :--- | :--- | :---: | :--- |
| **Cách 1: Canny + HOG (Handcrafted CV)** | Auto-Canny đưa ảnh thật về biên nét + HOG (`16×16` cells, 9 bins, `2×2` L2-Hys blocks) + mật độ cạnh lưới `8×8` + 7 Hu Moments (`core/representations/canny_hog.py`) | **1835-D** | Biểu diễn thủ công thuần hình học & phân bố hướng gradient cục bộ trên không gian 2D |
| **Cách 2: Trained Asymmetric LoRA-CLIP (VLM)** | Photo Tower (Frozen CLIP ViT-B/32 + Photo Bottleneck Residual Adapter) và Sketch Tower (`SketchCVPreprocessor` + CLIP ViT-B/32 LoRA/LayerNorm + `SpatialAttentionPool` + Sketch Adapter) (`core/representations/lora_clip.py`) | **512-D** | Biểu diễn ngữ nghĩa đa phương thức bất đối xứng, giữ nguyên thông tin ảnh chụp và căn chỉnh không gian với phác thảo |

---

## 4. Kết quả định lượng (`Hit@5` & các chỉ số bổ trợ)

Kết quả trích từ [`outputs/benchmark_comparison.json`](outputs/benchmark_comparison.json):

| Cách biểu diễn | **Hit@5** | P@1 | P@3 | P@5 | R@5 | MRR | mAP | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canny + HOG (Handcrafted CV)** | **7/10 (70.0%)** | 60.00% | 46.67% | 36.00% | 18.00% | 66.83% | 39.39% | 3.57 ms/query |
| **Trained Asymmetric LoRA-CLIP (VLM)** | **10/10 (100.0%)** | 100.00% | 90.00% | 86.00% | 43.00% | 100.00% | 84.60% | 9.89 ms/query |

### Bảng 10 truy vấn, ID đáp án chuẩn & Top-5 kết quả (`per_query_results.csv`)

| Query | Lớp (Split 2) | 10 ID phù hợp (Ground Truth) | Canny + HOG Top-5 (Hit@5 / AP) | LoRA-CLIP Top-5 (Hit@5 / AP) |
| :--- | :--- | :--- | :--- | :--- |
| `q_01` | `cabin` (unseen) | `img_006, img_021, img_024, img_025, img_030, img_031, img_034, img_036, img_037, img_050` | `img_030, img_018, img_036, img_034, img_015` (**HIT**, AP 55.76%) | `img_021, img_034, img_030, img_050, img_036` (**HIT**, AP 98.09%) |
| `q_02` | `door` (unseen) | `img_011, img_015, img_016, img_019, img_023, img_026, img_032, img_033, img_040, img_042` | `img_023, img_016, img_032, img_047, img_010` (**HIT**, AP 62.81%) | `img_019, img_040, img_023, img_032, img_026` (**HIT**, AP 100.0%) |
| `q_03` | `skyscraper` (unseen) | `img_003, img_004, img_010, img_013, img_017, img_022, img_035, img_045, img_046, img_047` | `img_050, img_009, img_047, img_039, img_046` (**HIT**, AP 34.99%) | `img_022, img_035, img_045, img_017, img_046` (**HIT**, AP 100.0%) |
| `q_04` | `church` (seen) | `img_001, img_002, img_007, img_009, img_012, img_018, img_027, img_028, img_029, img_039` | `img_032, img_019, img_023, img_011, img_010` (**MISS**, AP 20.41%) | `img_012, img_011, img_001, img_020, img_007` (**HIT**, AP 59.81%) |
| `q_05` | `skyscraper` (unseen) | `img_003, img_004, img_010, img_013, img_017, img_022, img_035, img_045, img_046, img_047` | `img_004, img_011, img_010, img_023, img_009` (**HIT**, AP 43.45%) | `img_022, img_045, img_047, img_017, img_046` (**HIT**, AP 100.0%) |
| `q_06` | `church` (seen) | `img_001, img_002, img_007, img_009, img_012, img_018, img_027, img_028, img_029, img_039` | `img_009, img_018, img_011, img_032, img_040` (**HIT**, AP 42.76%) | `img_002, img_007, img_012, img_027, img_001` (**HIT**, AP 98.33%) |
| `q_07` | `castle` (seen) | `img_005, img_008, img_014, img_020, img_038, img_041, img_043, img_044, img_048, img_049` | `img_020, img_019, img_038, img_004, img_011` (**HIT**, AP 38.27%) | `img_044, img_020, img_049, img_014, img_043` (**HIT**, AP 87.26%) |
| `q_08` | `door` (unseen) | `img_011, img_015, img_016, img_019, img_023, img_026, img_032, img_033, img_040, img_042` | `img_028, img_022, img_046, img_009, img_050` (**MISS**, AP 18.19%) | `img_011, img_042, img_007, img_027, img_001` (**HIT**, AP 38.94%) |
| `q_09` | `castle` (seen) | `img_005, img_008, img_014, img_020, img_038, img_041, img_043, img_044, img_048, img_049` | `img_011, img_028, img_009, img_004, img_039` (**MISS**, AP 18.37%) | `img_044, img_020, img_011, img_043, img_001` (**HIT**, AP 63.61%) |
| `q_10` | `cabin` (unseen) | `img_006, img_021, img_024, img_025, img_030, img_031, img_034, img_036, img_037, img_050` | `img_021, img_024, img_014, img_034, img_030` (**HIT**, AP 58.86%) | `img_024, img_036, img_021, img_037, img_006` (**HIT**, AP 100.0%) |

### Nhận xét trường hợp hệ thống xử lý chưa tốt (xem thêm `outputs/top5_grids/q_08.png` và `q_04.png`)
1. **Canny + HOG trượt hoàn toàn Top-5 (`Hit@5 = MISS`, `P@5 = 0%`) ở `q_04` (`church`), `q_08` (`door` vòm nhọn) và `q_09` (`castle`):**
   - Trên `q_04`, phác thảo các khối tháp đứng song song tạo phân bố gradient dọc tương tự cánh cửa nên Top-1..4 của Canny+HOG đều trả về `door` (`img_032, img_019, img_023, img_011`).
   - Trên `q_08`, cửa vòm nhọn Gothic có nét vươn đỉnh nhọn khiến HOG đồng nhất hóa nó với chóp nhà thờ (`img_028, img_009`) và tòa nhà cao tầng (`img_022, img_046`).
2. **Hạn chế của chính LoRA-CLIP trên `q_08` (`door` — AP giảm xuống `38.94%`, thấp nhất trong 10 truy vấn):**
   - Mặc dù Top-1 (`img_011`) và Top-2 (`img_042`) truy hồi đúng cửa gỗ vòm đá, từ Top-3 đến Top-5 (`img_007, img_027, img_001`) mô hình lại kéo về ảnh **nhà thờ đá cổ (`church`)**.
   - **Nguyên nhân kép:** (i) Về thị giác–ngữ nghĩa, cửa vòm nhọn Gothic chia sẻ chung bối cảnh đá cổ và vòm nhọn với nhà thờ đá; (ii) Trong Split 2, `door` là lớp **unseen** còn `church` là lớp **seen**, nên khi phác thảo thiếu ngữ cảnh tường nhà hay tay nắm cửa rõ ràng, không gian embedding bị hút về cụm ngữ nghĩa gần gũi đã thấy là `church`. Ngược lại, ảnh `img_011` (cửa đặt dưới vòm đá nhà thờ) cũng lọt vào Top-5 khi truy vấn `q_04` (`church`) và `q_09` (`castle`).

---

## 5. Cách chạy hệ thống

```powershell
# 1. Cài thư viện cần thiết (nếu chạy môi trường mới)
pip install -r requirements.txt

# 2. Chạy unit test kiểm tra toàn vẹn 50 ảnh, 10 queries & self-exclusion
python -m unittest discover -s tests -v

# 3. Chạy đánh giá định lượng & sinh lại biểu đồ + cache offline
python evaluate_compare.py
# Hoặc chạy nhanh từ cache đặc trưng đã trích xuất:
python evaluate_compare.py --use-cache

# 4. Khởi chạy giao diện web demo Gradio (so sánh trực quan Top-5)
python demo_app.py

# 5. Đóng gói lại notebook, Hugging Face bundle & file ZIP nộp bài
python scripts/build_notebook.py
python scripts/package_submission.py
```
