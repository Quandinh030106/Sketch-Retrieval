# Bộ dữ liệu CS232 TH2: 50 Ảnh Kiến Trúc (5 Lớp Tương Đồng) & 10 Truy Vấn Sketch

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
