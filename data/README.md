# Data Directory

- **`raw/custom_videos/visdrone_custom.mp4`**: Video nguồn chính của dự án (`1920×1080`, `30 FPS`, `5,746` frame, `191.53 giây`, chuẩn H.264, đã tách âm; được loại trừ khỏi Git theo `.gitignore` vì vượt giới hạn `100 MB`).
- **Bộ 6 nhãn chính + `other`:** `0: person`, `1: boat`, `2: motorbike`, `3: bicycle`, `4: truck`, `5: car` (xem chi tiết tại [configs/visdrone_custom.yaml](../configs/visdrone_custom.yaml) và [labeling_guidelines_custom.md](../docs/report/Detection/labeling_guidelines_custom.md)).
- **Quy tắc chia tập `70 / 10 / 20` (chống rò rỉ khung hình liền kề):** Chia theo **3 đoạn thời gian liền mạch** có vùng đệm `3 giây` giữa Train (`0–132s`), Val (`135–152s`) và Test (`155–191.5s`).
- **`processed/`**: Đã xuất hoàn chỉnh cuối Tuần 2 bằng `tools/export_cvat_to_yolo.py` (`508` ảnh, `33.354` hộp bao 6 lớp, `66` vùng `ignore`, gồm cả định dạng YOLO `.txt` và MOT `gt/gt.txt`; lưu cục bộ, không đẩy lên Git theo `.gitignore`).
