# Báo cáo Tuần 1 — Khảo sát Lý thuyết, Bộ Chỉ số & Chạy Thử Baseline YOLO11m

> **Nhánh:** `feature/week_1` (đã hoàn thành và merge vào `main`).
>
> **Lưu ý:** Lượt chạy demo dùng **YOLO11m Object Detection** (`weights/pretrained/yolo11m_visdrone.pt`, vẽ bounding box 10 lớp VisDrone), không phải bản Segmentation (`yolo11-seg`).

---

## 1. Công việc đã làm trong Tuần 1

1. **Dựng khung dự án & môi trường GPU:** khởi tạo cấu trúc `src/uav_vod/`, `tools/`, `configs/`, `tests/` trên GPU `RTX 3060 Laptop` (PyTorch, Ultralytics, OpenCV, `pytest`).
2. **Tổng hợp tài liệu & chốt bộ chỉ số đánh giá:**
   - Đọc và tóm tắt **18 bài báo** về UAV Detection (`01`–`11`) và Kalman Filter / Tracking (`12`–`18`) tại [docs/papers/README.md](../papers/README.md), [references.md](../papers/references.md), [papers_summary.md](../papers/papers_summary.md).
   - Chốt quy ước chia tập và các chỉ số đo Detection (`mAP@50`, `P/R/F1`, `Small Recall < 32×32 px`, phân loại `FP`/`FN`) + Tracking (`HOTA`, `IDF1`, `IDSW`, `MOTA`, `FPS`) tại [experiment_protocol_and_metrics.md](experiment_protocol_and_metrics.md) và [kalman_filter_and_mot.md](Tracking/kalman_filter_and_mot.md).
   - Ghi nhận mốc baseline tham chiếu trên chuỗi 4K `uav0000268_05773_v` ([baseline_yolo11m_4k.md](Detection/baseline_yolo11m_4k.md)): `mAP@50 = 0.2524`, `Small Recall = 2.43%` (`46 / 1,891`) — cho thấy vật thể nhỏ là điểm yếu lớn nhất khi đưa ảnh UAV vào mạng.
3. **Chạy thử mô hình gốc trên video thực tế (`visdrone_custom.mp4`):**
   - Viết script [tools/run_video_inference.py](../../tools/run_video_inference.py) để đo `FPS_det`/`FPS_e2e`, đếm box theo lớp/kích thước, lưu ảnh mẫu và xuất `demo.mp4`.
   - Chạy `yolo11m_visdrone.pt` (chưa fine-tune) trên toàn bộ `visdrone_custom.mp4` để xem thực tế mô hình yếu ở đâu trước khi thiết kế bộ nhãn Tuần 2.

---

## 2. Cấu hình chạy thử Video Demo

- **Thư mục kết quả:** `outputs/yolo11m_visdrone_det_img1280_visdrone_custom/` ([summary.json](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/summary.json), [per_frame.csv](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/per_frame.csv), `samples/` và [demo_baseline_week1.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_baseline_week1.zip)).
- **Lệnh chạy lại** *(từ Tuần 3, `visdrone_custom.mp4` được đưa vào thư mục `train/`)*:
  ```powershell
  python tools/run_video_inference.py --video data/raw/custom_videos/train/visdrone_custom.mp4 --model-key yolo11m_visdrone --imgsz 1280 --conf 0.25 --nms-iou 0.45 --max-det 500 --half --save-video --sample-interval-sec 25
  ```

| Hạng mục | Cấu hình |
| :--- | :--- |
| Video đầu vào | `visdrone_custom.mp4` (`1920 × 1080`, `30 FPS`, `5,746` frame, `191.53s`) |
| Mô hình | `yolo11m_visdrone` (`weights/pretrained/yolo11m_visdrone.pt`, `20.06M` tham số, VisDrone 10 lớp, bỏ lớp `10: others`) |
| Tham số suy luận | `imgsz = 1280`, `conf ≥ 0.25`, `nms_iou = 0.45`, `max_det = 500`, `FP16 = true` |
| Tracker | Chưa bật (chạy Detection đơn khung hình) |
| Phần cứng | `NVIDIA GeForce RTX 3060 Laptop GPU` |

---

## 3. Kết quả định lượng trên toàn video

### 3.1 Tổng quan & tốc độ

| Chỉ số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| Tổng số box phát hiện | `191,818` | Trên `5,746` khung hình |
| Trung bình / Trung vị / P95 | `33.38` / `29.0` / `86.0` box/frame | Chênh lệch lớn giữa đoạn đầu thưa và đoạn chợ/cầu cảng |
| Đông nhất (`Peak`) | `110` box | Frame `5042` (`t = 168.03s`) |
| Ít nhất (`Min`) | `0` box | Frame `317` (`t = 10.53s`), tổng `44` frame không có box |
| Tốc độ suy luận (`FPS_det`) | **`37.3 FPS`** (`26.84 ms`/frame) | Đạt mức thời gian thực (`> 30 FPS`) ở bước detect |
| Tốc độ toàn pipeline (`FPS_e2e`) | **`22.2 FPS`** (`45.07 ms`/frame) | Tính cả đọc video, detect, vẽ box và ghi `demo.mp4` (`259.89s`) |

### 3.2 Phân bố kích thước box (ngưỡng COCO)

| Nhóm kích thước | Số lượng box | Tỷ lệ |
| :--- | :---: | :---: |
| Nhỏ (`< 32 × 32 px`) | **`116,918`** | **`60.95%`** |
| Vừa (`32² – 96² px`) | `72,118` | `37.60%` |
| Lớn (`≥ 96 × 96 px`) | `2,782` | `1.45%` |

### 3.3 Phân bố theo 10 lớp VisDrone

| Class ID | Lớp VisDrone | Số box | Tỷ lệ (%) | TB / frame | Conf TB |
| :-: | :--- | :---: | :---: | :---: | :---: |
| `0` | `pedestrian` | `108,748` | `56.69%` | `18.93` | `0.4753` |
| `9` | `motor` | `45,177` | `23.55%` | `7.86` | `0.4742` |
| `1` | `people` | `22,596` | `11.78%` | `3.93` | `0.3772` |
| `6` | `tricycle` | `3,164` | `1.65%` | `0.55` | `0.3945` |
| `2` | `bicycle` | `3,155` | `1.64%` | `0.55` | `0.4482` |
| `5` | `truck` | `3,078` | `1.60%` | `0.54` | `0.5689` |
| `7` | `awning-tricycle` | `3,072` | `1.60%` | `0.53` | `0.4502` |
| `3` | `car` | `1,588` | `0.83%` | `0.28` | `0.5527` |
| `4` | `van` | `1,221` | `0.64%` | `0.21` | `0.4325` |
| `8` | `bus` | `19` | `0.01%` | `0.00` | `0.3348` |
| — | **`boat` (có trong video)** | **`0`** | **`0.00%`** | **`0.00`** | **VisDrone không có lớp này** |

### 3.4 Mật độ theo từng đoạn thời gian

| Đoạn thời gian | Số frame | Tổng box | TB / frame | 3 lớp nhiều nhất |
| :--- | :---: | :---: | :---: | :--- |
| `0s – 132s` | `3,961` | `79,410` | `20.05` | `pedestrian`, `motor`, `people` |
| `132s – 135s` | `89` | `4,059` | `45.61` | `pedestrian`, `motor`, `people` |
| `135s – 152s` | `511` | `36,783` | `71.98` | `pedestrian`, `motor`, `people` |
| `152s – 155s` | `89` | `6,262` | `70.36` | `pedestrian`, `people`, `motor` |
| `155s – 191.5s` | `1,096` | `65,304` | `59.58` | `pedestrian`, `motor`, `people` |

---

## 4. Ảnh mẫu đầu ra

Thư mục `outputs/yolo11m_visdrone_det_img1280_visdrone_custom/` lưu `summary.json`, `per_frame.csv` (`5,746` dòng), `17` ảnh mẫu trong `samples/` và `demo.mp4` (`~1.41 GB`, tải bản `.zip` tại [demo_baseline_week1.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_baseline_week1.zip)).

| Đoạn bến cảng đầu video (`f=901, t=30s, 9 box`) | Khung hình đông nhất (`f=5042, t=168s, 110 box`) |
| :---: | :---: |
| ![Sample f0901](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/samples/sample_f0901_t030s_n9.jpg) | ![Peak f5042](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/samples/peak_f5042_t168s_n110.jpg) |

---

## 5. 4 vấn đề thực tế rút ra từ bản gốc

1. **Không có lớp tàu thuyền (`boat = 0`):** đoạn cảng cá có nhiều tàu thuyền nhưng bộ nhãn VisDrone chỉ tập trung đường phố, nên mô hình bỏ qua hoàn toàn hoặc nhận nhầm sang xe.
2. **Rớt nhiều vật nhỏ (`60.95% < 32×32 px`):** người và xe máy ở xa có điểm tin cậy thấp, khung xuất hiện chập chờn giữa các frame liên tiếp.
3. **Bộ nhãn VisDrone 10 lớp bị rối với bối cảnh cảng cá:** `pedestrian` và `people` tách đôi gây trùng lấn; các lớp hiếm/không phù hợp như `tricycle`, `awning-tricycle`, `van`, `bus` sinh nhiều báo nhầm.
4. **Chưa đo được `mAP`, `P/R/F1`, `HOTA`:** vì chưa có nhãn Ground Truth (GT) cho `visdrone_custom.mp4`.

---

## 6. Hướng xử lý sang Tuần 2 (`feature/week_2`)

1. Chốt bộ **6 nhãn** phù hợp với cảnh thực tế (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car` + `ignore`) tại [configs/visdrone_custom.yaml](../../configs/visdrone_custom.yaml) và [labeling_guidelines_custom.md](Detection/labeling_guidelines_custom.md).
2. Trích khung hình từ `visdrone_custom.mp4`, dựng CVAT cục bộ, chạy gợi ý nhãn ban đầu (`yolo11m_visdrone` + `yolo11s_coco` cho `boat`) rồi sửa tay thành bộ GT sạch.
