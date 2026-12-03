# Kịch bản Video Demo (Tối đa 3 phút) & Hướng dẫn Demo trực tiếp tại lớp (05/12)

Mục tiêu đánh giá của giảng viên: **trình bày bài toán rõ ràng, demo mượt hai truy vấn (1 ca tốt + 1 ca hạn chế), và giải thích được lựa chọn kỹ thuật & kết quả thực tế**.

---

## Phần A: Kịch bản Video Demo <= 3 phút (Chuẩn timeline 2 phút 45 giây)

> Chuẩn bị sẵn 2 cửa sổ trước khi bấm quay:
> 1. **Slide thuyết trình của nhóm** (bắt đầu từ Slide giới thiệu & Slide bảng kết quả).
> 2. **Gradio Demo App (`python demo_app.py`)** mở sẵn trên trình duyệt (`http://127.0.0.1:7860`).

### 0:00 – 0:45 | Giới thiệu bài toán, bộ 50 ảnh & 2 cách biểu diễn *(Đinh Phạm Anh Quân)*
- **Trên màn hình:** Mở Slide giới thiệu bài toán & bộ 50 ảnh 5 lớp của nhóm.
- **Lời nói gợi ý:**
  - *"Chào thầy, nhóm em gồm Đinh Phạm Anh Quân và Đinh Mạnh Hùng thực hiện đề tài **Tìm ảnh kiến trúc từ bản vẽ phác thảo tay**. Nhu cầu thực tế là giúp kiến trúc sư hoặc người thiết kế tìm nhanh ảnh tham khảo thực tế từ nét vẽ sơ bộ. Tiêu chí tương tự là trả về ảnh chụp cùng loại công trình và đồng nhất cấu trúc hình dáng."*
  - *"Nhóm thu thập **50 ảnh từ The Sketchy Database**, cố ý chọn **5 lớp dễ nhầm qua nét vẽ**: Nhóm 1 gồm `castle`, `skyscraper`, `church` và Nhóm 2 gồm `door`, `cabin`, cùng **10 truy vấn phác thảo** có ID đáp án ghi trước khi chạy."*
  - *"Nhóm so sánh 2 cách biểu diễn khác hẳn nhau: Cách 1 là **Canny + HOG** rút biên cạnh & histogram gradient 1835 chiều thuần xử lý ảnh; Cách 2 là **Trained Asymmetric LoRA-CLIP** theo nhánh VLM của baseline, mã hóa bất đối xứng giữa nét vẽ và ảnh RGB thành vector 512 chiều."*

### 0:45 – 1:15 | Tổng quan kết quả Hit@5 & Self-Exclusion *(Đinh Mạnh Hùng)*
- **Trên màn hình:** Chuyển sang Slide bảng tổng hợp kết quả + biểu đồ so sánh (`outputs/comparison_chart.png`).
- **Lời nói gợi ý:**
  - *"Hệ thống luôn kiểm tra MD5 và ID để loại chính ảnh truy vấn nếu xuất hiện trong kho. Sau đó đo trên Top-5 kết quả: **Canny + HOG đạt Hit@5 = 7/10 (70%), mAP = 39.39%**; còn **Asymmetric LoRA-CLIP đạt Hit@5 = 10/10 (100%), mAP = 84.60%**."*

### 1:15 – 2:00 | Demo trực tiếp Truy vấn làm TỐT (`q_03.png` — `skyscraper`) *(Đinh Phạm Anh Quân)*
- **Trên màn hình:** Chuyển sang Gradio Web UI (`demo_app.py`), bấm chọn ví dụ **`q_03.png`** (`skyscraper`), nhấn **Truy vấn & So sánh Top-5**.
- **Chỉ vào kết quả và giải thích:**
  - *"Ở truy vấn `q_03` (phác thảo tòa nhà chọc trời — lớp Unseen), **LoRA-CLIP trả 5/5 ảnh đúng `skyscraper` (P@5 = 100%, AP = 100%)** vì nhận diện được ngữ nghĩa nhà kính cao tầng dù chưa từng thấy lớp này khi train."*
  - *"Trong khi đó, **Canny + HOG chỉ đạt 2/5 đúng (`P@5 = 40%`)**: hạng 1 lại trả nhầm ảnh nhà gỗ `img_050` vì có ống khói đá cao ở giữa tạo biên cạnh giống hình tháp chọc trời, hạng 2 và 4 trả nhầm nhà thờ `img_009`, `img_039`."*

### 2:00 – 2:50 | Demo trực tiếp Truy vấn HẠN CHẾ (`q_08.png` — `door` vòm nhọn) *(Đinh Mạnh Hùng)*
- **Trên màn hình:** Bấm chọn ví dụ **`q_08.png`** (`door` vòm Gothic), nhấn **Truy vấn & So sánh Top-5**.
- **Chỉ vào kết quả và giải thích kỹ:**
  - *"Đây là ca mà cả hai phương pháp đều bộc lộ điểm yếu đúng như thiết kế bộ 5 lớp nhầm lẫn:*
    - ***Canny + HOG trượt hoàn toàn Top-5 (`Hit@5 = MISS`, 0/5 đúng)**: nét vòm nhọn và trục dọc làm HOG nhầm sang mái nhọn nhà thờ `img_028`, `img_009` và tháp `skyscraper` `img_022`, `img_046`.*
    - ***LoRA-CLIP cũng giảm mạnh xuống còn AP = 38.94% (thấp nhất trong 10 query)**: hạng 1 và 2 đúng là cửa gỗ vòm đá (`img_011`, `img_042`), nhưng hạng 3–5 lại kéo ra ảnh **nhà thờ đá cổ (`img_007, img_027, img_001`)**. Lý do là phác thảo chỉ có khung vòm Gothic mà không có bối cảnh tường nhà/tay nắm cửa rõ, cộng thêm `door` là lớp **Unseen** còn `church` là lớp **Seen** trong Split 2 nên embedding bị kéo về cụm ngữ nghĩa nhà thờ đá."*

---

## Phần B: Chuẩn bị 1–2 phút Demo trực tiếp tại lớp (Thứ Bảy 05/12)

### Chuẩn bị kỹ thuật
1. Trước giờ học, chạy sẵn tại máy laptop:
   ```powershell
   cd "d:\UIT Files\Tài liệu CS_Base\CS232\THỰC HÀNH\TH2"
   python demo_app.py
   ```
   *(Hoặc mở link Hugging Face Space đã deploy làm dự phòng).*
2. Thư mục `data/demo_unseen_queries/` đã có sẵn **4 ảnh phác thảo mới** ngoài tập 10 truy vấn để thầy thử bất kỳ lúc nào:
   - `demo_extra_01_skyscraper.png`
   - `demo_extra_02_church.png`
   - `demo_extra_03_door.png`
   - `demo_extra_04_cabin.png`
   - Hoặc có thể vẽ trực tiếp trên bảng **Canvas Vẽ tay** tích hợp sẵn trong `demo_app.py` (tab **Vẽ tay trực tiếp**)!

### Bộ câu hỏi phản biện nhanh (1 câu trả lời sắc nét / người)
- **Hỏi: Tại sao hai cách biểu diễn lại khác nhau bản chất?**
  - **Đáp:** *Canny + HOG chỉ mã hóa cấu trúc cạnh 2D và hướng gradient theo lưới không gian cố định nên mất thông tin ngữ nghĩa & dễ nhiễu bởi hậu cảnh. Ngược lại, Asymmetric LoRA-CLIP giữ nguyên đặc trưng ngữ nghĩa RGB của ảnh kho qua Photo Tower và căn chỉnh nét vẽ qua Sketch Tower (CLS + 49 patch tokens), cho phép đối chiếu cấp độ khái niệm + hình học.*
- **Hỏi: Tại sao nhóm không dùng ảnh màu thuần hay Histogram màu?**
  - **Đáp:** *Vì đầu vào là bản vẽ phác thảo nét đen trắng (không có thông tin màu sắc), nên dùng histogram màu sẽ vô nghĩa khi so giữa sketch và ảnh màu. Hai cách hợp lý cho truy vấn phác thảo là trích cạnh thủ công (Canny+HOG) vs VLM đa phương thức (LoRA-CLIP).*
- **Hỏi: Nếu thử vẽ hoặc đưa ảnh mới bị sai, làm sao giải thích tại chỗ?**
  - **Đáp:** Quan sát ngay **3 yếu tố** trong Top-5 trả về: (1) Nếu Canny+HOG sai -> kiểm tra nền ảnh kho nhiều chi tiết cây/gạch hoặc góc xoay/tỷ lệ khác biệt; (2) Nếu LoRA-CLIP nhầm giữa `door`/`church`/`castle` -> chỉ ra **giao thoa ngữ nghĩa-hình học** (vòm đá, tháp nhọn) và trạng thái Seen (`castle, church`) vs Unseen (`door, skyscraper, cabin`).
