# Báo cáo Tuần 2 — Dựng CVAT & Gán Nhãn Ground Truth 6 Lớp (`508` Khung Hình)

> **Nhánh:** `feature/week_2` (đã hoàn thành và merge vào `main`).
>
> **Bản sao lưu cuối Tuần 2 (lưu cục bộ):** `data/processed/visdrone_custom/cvat_backups/snapshot_20261228_222524/` và dump PostgreSQL `cvat_db_20261228_234550.dump`.

---

## 1. Công việc đã hoàn thành trong Tuần 2

Từ 4 vấn đề phát hiện ở Tuần 1 ([week_1_report.md](week_1_report.md)), Tuần 2 tập trung xây dựng trọn bộ dữ liệu **Ground Truth (GT) 6 lớp** (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car` + `ignore`):

1. Chốt quy ước gán nhãn 6 lớp ([labeling_guidelines_custom.md](Detection/labeling_guidelines_custom.md)) và cấu hình [configs/visdrone_custom.yaml](../../configs/visdrone_custom.yaml).
2. Viết [tools/extract_custom_frames.py](../../tools/extract_custom_frames.py) trích `508` ảnh (`1920×1080`, JPEG `95`) từ `visdrone_custom.mp4`.
3. Dựng **CVAT Local Docker** dùng Docker Named Volumes (`cvat_cvat_db`, `cvat_cvat_data`) và viết hướng dẫn tắt/bật/sao lưu tại [docs/cvat/README.md](../cvat/README.md).
4. Viết bộ script hỗ trợ gán nhãn và xuất dữ liệu:
   - [tools/prelabel_cvat_jobs.py](../../tools/prelabel_cvat_jobs.py): chạy gợi ý nhãn (`yolo11m_visdrone` + `yolo11s_coco`), hỗ trợ cắt lát (`--tiled`), nối track bù chuyển động camera (`--as-tracks`) và nạp trọng số tự train (`--custom-weights`).
   - [tools/propagate_cvat_tracks.py](../../tools/propagate_cvat_tracks.py): lan truyền khung đã sửa chuẩn sang các frame kế bằng Homography (Optical Flow + RANSAC).
   - [tools/export_cvat_to_yolo.py](../../tools/export_cvat_to_yolo.py): xuất song song nhãn **YOLO `.txt`**, **MOT `gt/gt.txt`**, `ignore_regions.json`, thống kê lớp, ảnh kiểm tra và kiểm định lỗi trùng lặp (`IoU ≥ 0.85`).
5. Rà soát và sửa tay toàn bộ **6 Jobs (`Job 21 → Job 26`, đủ `508/508` ảnh)**, xuất thành công bộ GT sạch: **`33,354` box 6 lớp**, **`66` vùng `ignore`**, **`0` khung rỗng**, **`0` box vượt biên**, **`0` cặp trùng lặp**.

---

## 2. Trích xuất khung hình & quy trình trên CVAT

Từ video gốc `visdrone_custom.mp4` (`1920 × 1080`, `30 FPS`, `5,746` frame, `191.53s`), lấy mẫu mỗi `11` frame (`stride = 11`, `~2.73 FPS`), bỏ qua 2 vùng đệm `3s` (`132–135s` và `152–155s`, tổng `178` frame), thu được `508` ảnh chia thành 6 Jobs trên CVAT:

| Task trên CVAT (Tuần 2) | Thời gian | Frame gốc | Số ảnh | Jobs CVAT |
| :--- | :---: | :---: | :---: | :--- |
| Task 5 | `0.0s – 132.0s` | `1 – 3961` | `361` | Job 21 (`0..99`), Job 22 (`100..199`), Job 23 (`200..299`), Job 24 (`300..360`) |
| Task 6 | `135.0s – 151.87s` | `4051 – 4557` | `47` | Job 25 (`0..46`) |
| Task 7 | `155.0s – 191.3s` | `4651 – 5740` | `100` | Job 26 (`0..99`) |
| **Tổng** | — | — | **`508`** | **6 Jobs (đã kiểm định sạch)** |

*(Ghi chú chuyển sang Tuần 3: theo góp ý của giảng viên về chống rò rỉ dữ liệu cùng bối cảnh, toàn bộ `508` ảnh từ `visdrone_custom.mp4` đã được gom chung vào `data/processed/visdrone_custom/train/`, còn `val/` và `test/` dùng các video UAV độc lập khác.)*

```mermaid
flowchart LR
    A["visdrone_custom.mp4 (5,746 frame)"] --> B["extract_custom_frames.py (stride=11 -> 508 ảnh)"]
    B --> C["CVAT Local Docker (Job 21..26)"]
    C --> D["prelabel_cvat_jobs.py (Pretrained / Custom + Tiling)"]
    D --> E["Sửa tay trên CVAT + Homography Propagation"]
    E --> F["export_cvat_to_yolo.py (YOLO .txt + MOT gt.txt + QA)"]
    F -. "Lặp lại với trọng số mới" .-> D
```

Ảnh kiểm tra mẫu hộp bao GT: [outputs/gt_preview/frame_0001_gt.jpg](../../outputs/gt_preview/frame_0001_gt.jpg).

---

## 3. Thống kê bộ dữ liệu `508` khung hình đã xuất

Số liệu lấy từ `data/processed/visdrone_custom/export_summary.json` (`snapshot_20261228_222524`):

### 3.1 Kiểm định chất lượng theo đoạn

| Đoạn CVAT | Ảnh | Tổng box 6 lớp | TB / frame | `ignore` | Vật nhỏ `<32×32 px` | Vượt biên / rỗng | Trùng `IoU ≥ 0.85` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Job 21–24 | `361` | `21,143` | `58.57` | `7` | `12,107` (`57.26%`) | `0 / 0` | `0` |
| Job 25 | `47` | `4,648` | `98.89` | `0` | `2,316` (`49.83%`) | `0 / 0` | `0` |
| Job 26 | `100` | `7,563` | `75.63` | `59` | `3,470` (`45.88%`) | `0 / 0` | `0` |
| **Tổng** | **`508`** | **`33,354`** | **`65.66`** | **`66`** | **`17,893` (`53.65%`)** | **`0 / 0`** | **`0`** |

### 3.2 Số lượng box theo từng lớp

| Class ID | Nhãn | Job 21–24 (`361` ảnh) | Job 25 (`47` ảnh) | Job 26 (`100` ảnh) | Tổng (`508` ảnh) | Tỷ lệ |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `person` | `8,795` | `2,925` | `3,322` | **`15,042`** | `45.10%` |
| `2` | `motorbike` | `5,234` | `1,271` | `3,242` | **`9,747`** | `29.22%` |
| `1` | `boat` | `5,831` | `445` | `853` | **`7,129`** | `21.37%` |
| `4` | `truck` | `1,055` | `7` | `117` | **`1,179`** | `3.53%` |
| `5` | `car` | `172` | `0` | `27` | **`199`** | `0.60%` |
| `3` | `bicycle` | `56` | `0` | `2` | **`58`** | `0.17%` |

### 3.3 Các nhóm lỗi nhãn chính đã sửa

- **Job 21 & 22 (đầu cầu cảng & đường phố):** sửa giật cho `13` track tàu cá và xe tải từ mốc Frame 43/49, nối liền `8` track sang Job 22, xóa `12` track auto trùng; sửa đứt cặp người đi xe đạp (`#73/#75`), người bị nhận trễ (`#110`, `#173`), bổ sung `6` track quanh Frame 90 và `2` ca nô (`#1150/#1151`), sửa nhầm `bicycle → motorbike` (`#1146`), nắn lại `BOAT 74` (`#1091`) và tách người cúi ở `f=82..95` (`#3477`).
- **Job 25 & 26 (cầu cảng đông & cuối bến):** chạy lại bằng trọng số fine-tune trung gian để chuyển shapes rời sang track mượt (`Job 25`: `334` tracks; `Job 26`: `525` tracks).
  - *Job 25:* xóa xe máy giả (người bưng rổ `#3548`, xe đẩy `#3688/#3786`), kéo đủ `3` xe máy góc ảnh tới hết `f=46`.
  - *Job 26:* tách các cụm thuyền đậu song song sát cầu cảng (`#3972/#3988`, `#4077/#4160/#4176`, `#4227/#4337/#4338`, `#4339/#4281/#4340/#4319`, `#4310/#4341/#4302/#4309/#4342`), **đổi xe lu đỏ `#4298` từ `boat` → `ignore` (`59` khung)** để tránh báo giả, thêm xe sedan đỏ cuối `f=99` (`#4314`) và xóa các box trùng (`#4098`, `#4304`, `#4306`, `#4311`, `#4313`, `#4334`, `#4336`) đưa lỗi trùng về `0`.

---

## 4. Góp ý từ Giảng viên & định hướng Tuần 3

1. **Đủ 100% nhãn GT:** toàn bộ `508/508` ảnh đưa vào huấn luyện đều có GT kiểm định đầy đủ (không chỉ gán mẫu 5–10%).
2. **Chống Data Leakage bằng video độc lập:** `508` ảnh của `visdrone_custom.mp4` thuộc cùng 1 chuyến bay/bối cảnh, nên cần dùng **các video UAV quay ở địa điểm khác** cho `val/` và `test/` khi chốt điểm đánh giá cuối ở Tuần 3.
3. **Chuyển sang `feature/week_3`:** chấm baseline 6 lớp, fine-tune Detection (`v1 → v2_tuned → v3_al508`), phân bổ bộ video độc lập `70/10/20` và triển khai Tracking (`BoT-SORT`/`ByteTrack`).
