# Nội dung dán vào ô Văn bản trực tuyến (Moodle CS232)

Link video demo (<= 3 phút): <DÁN_LINK_YOUTUBE_HOẶC_GOOGLE_DRIVE_CÔNG_KHAI_TẠI_ĐÂY>
(Đã bật quyền xem cho giảng viên)

Link demo trực tuyến (Hugging Face Space - tùy chọn): <DÁN_LINK_HF_SPACE_NẾU_CÓ>

Tóm tắt kết quả nhóm:
- Đề tài: Tìm ảnh kiến trúc tương tự từ bản vẽ phác thảo tay (50 ảnh / 5 lớp dễ nhầm lẫn: castle, skyscraper, church, door, cabin; 10 truy vấn phác thảo từ The Sketchy Database).
- So sánh 2 cách biểu diễn:
  1. Canny + HOG (Handcrafted CV, 1835-D): Hit@5 = 7/10 (70.0%), P@5 = 36.00%, MRR = 66.83%, mAP = 39.39% (3.57 ms/query).
  2. Trained Asymmetric LoRA-CLIP (VLM, 512-D): Hit@5 = 10/10 (100.0%), P@5 = 86.00%, MRR = 100.00%, mAP = 84.60% (9.89 ms/query).
- Ca minh họa trong video: Trường hợp tốt (q_03 skyscraper — LoRA-CLIP đạt AP 100% vs Canny+HOG nhầm ống khói cabin) và trường hợp hạn chế (q_08 door vòm Gothic — Canny+HOG MISS 0%, LoRA-CLIP giảm AP xuống 38.94% do nhầm sang nhà thờ đá church).
