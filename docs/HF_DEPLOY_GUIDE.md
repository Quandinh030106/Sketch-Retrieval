# Hướng dẫn Deploy Demo lên Hugging Face Spaces (Miễn phí 16GB RAM)

Thư mục `deploy_hf_space/` đã được đóng gói đầy đủ để đẩy thẳng lên Hugging Face Spaces (SDK Gradio 6.31.0, CPU Basic miễn phí — không cần thuê GPU).

## Các bước triển khai
1. Đăng nhập Hugging Face (`https://huggingface.co/new-space`), tạo Space mới:
   - **Space SDK:** `Gradio`
   - **Hardware:** `CPU basic (2 vCPU · 16 GB · FREE)`
2. Tải toàn bộ file & thư mục bên trong `deploy_hf_space/` lên repository của Space:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `core/`
   - `data/` (gồm 50 ảnh kho, 10 truy vấn và 4 ảnh dự phòng trong `data/demo_unseen_queries/`)
   - `cache/` (`features_cache.npz` giúp khởi động tức thì)
   - `outputs/benchmark_comparison.json`
3. Khi chạy trên Hugging Face Space:
   - `Canny + HOG` chạy trực tiếp trên CPU cho mọi ảnh upload / vẽ tay.
   - `Trained Asymmetric LoRA-CLIP` tự động tải checkpoint `best_seco_lora_clip.pt` từ Hugging Face Dataset `quan030106/sketchy_photos` (mất ~15–20 giây ở lần khởi động đầu tiên) để hỗ trợ suy luận trực tiếp bất kỳ ảnh phác thảo mới nào của giảng viên.
