# Data Directory

- **`raw/visdrone_vid/`**: Dữ liệu gốc VisDrone2019-VID gồm nhãn GT chuẩn trong `annotations/` (đã lưu trên Git) và chuỗi ảnh khung hình trong `sequences/` (tải từ HuggingFace `huseyincavus/visdrone2019-vid`, không đẩy ảnh thô lên Git).
- **`processed/visdrone_vid/`**: Tự động tạo khi chạy script chuẩn hóa YOLO theo phân hoạch `56/7/17` (~`70/10/20`):
  ```powershell
  python tools/prepare_visdrone_vid.py --split-mode official --train-stride 4
  ```
