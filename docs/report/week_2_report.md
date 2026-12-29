# Báo cáo Hoàn thiện Tuần 2 — Xây dựng Pipeline Gán Nhãn CVAT, Hoàn tất Bộ Dữ liệu Ground Truth 6 Lớp (`508` Khung Hình) & Xuất YOLO/MOT

> **Nhánh phát triển:** `feature/week_2` (**Đã hoàn thiện — Sẵn sàng merge vào `main` và bàn giao sang `feature/week_3`**).
>
> **Ảnh chụp dữ liệu đối chiếu cuối Tuần 2:** `data/processed/visdrone_custom/cvat_backups/snapshot_20261228_222524/` & bản dump PostgreSQL `cvat_db_20261228_234550.dump` *(lưu cục bộ, không đẩy lên Git)*.

---

## 1. Mục tiêu & Tóm tắt kết quả hoàn thành Tuần 2

Từ kết quả chạy thử Tuần 1 ([week_1_report.md](week_1_report.md)) cho thấy mô hình pretrained `yolo11m_visdrone` bỏ sót hoàn toàn tàu thuyền (`boat = 0`) và chịu suy hao mạnh trên vật thể nhỏ (`60.95% < 32×32 px`), Tuần 2 tập trung xây dựng và hoàn thiện trọn vẹn quy trình dữ liệu **Ground Truth (GT) 6 lớp** (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car` + `ignore`):

- **Toàn bộ hạng mục đã hoàn thành 100%:**
  1. Ban hành tài liệu quy ước gán nhãn 6 lớp ([labeling_guidelines_custom.md](Detection/labeling_guidelines_custom.md)) và cấu hình [configs/visdrone_custom.yaml](../../configs/visdrone_custom.yaml).
  2. Xây dựng công cụ trích xuất khung hình sạch [tools/extract_custom_frames.py](../../tools/extract_custom_frames.py) và xuất **`508` khung hình** (`1920×1080`, JPEG `95`) từ `visdrone_custom.mp4`.
  3. Triển khai hạ tầng **CVAT Local Docker** bền vững trên Docker Named Volumes (`cvat_cvat_db`, `cvat_cvat_data`), viết hướng dẫn tắt/bật và sao lưu 2 lớp không mất dữ liệu tại [docs/cvat/README.md](../cvat/README.md).
  4. Xây dựng đầy đủ bộ công cụ gán nhãn bán tự động & xuất dữ liệu (*Human-in-the-loop*):
     - [tools/prelabel_cvat_jobs.py](../../tools/prelabel_cvat_jobs.py): kết hợp `yolo11m_visdrone.pt` + `yolo11s_coco.pt`, suy luận cắt lát (`--tiled`), nối track có bù chuyển động camera (`--as-tracks`) và hỗ trợ **Active Learning** (`--custom-weights`).
     - [tools/propagate_cvat_tracks.py](../../tools/propagate_cvat_tracks.py): lan truyền hộp bao chuẩn bằng ma trận **Homography** (Optical Flow + RANSAC) + khớp mẫu.
     - [tools/export_cvat_to_yolo.py](../../tools/export_cvat_to_yolo.py): sao lưu JSON toàn bộ các Job CVAT, nội suy đầy đủ track theo từng khung hình, xuất song song định dạng **YOLO `.txt`**, **MOT `gt/gt.txt`**, vùng **`ignore_regions.json`**, bảng phân bố lớp `class_distribution.csv`, ảnh QA preview và tự động phát hiện box trùng lặp (`IoU ≥ 0.85`).
  5. Hoàn tất rà soát thủ công trọng điểm kết hợp **Active Learning** cho toàn bộ **6 Jobs (`Job 21 → Job 26`, đủ `508/508` khung hình)**, xử lý sạch toàn bộ lỗi trùng lặp, cụm thuyền neo song song sát cầu cảng, người cúi/ngồi và gán nhãn `ignore` cho vật gây nhiễu mạnh (xe lu đỏ cuối cầu cảng).
  6. Xuất thành công bộ dữ liệu sạch hoàn chỉnh: **`508` ảnh**, **`33.354` hộp bao 6 lớp**, **`66` vùng `ignore`**, **`0` khung rỗng**, **`0` box vượt biên**, **`0` cặp trùng lặp `IoU ≥ 0.85`**.
  7. Tiếp thu và ghi nhận lộ trình học thuật từ **Giảng viên hướng dẫn** về yêu cầu **100% Ground Truth** và **chống rò rỉ dữ liệu video (Data Leakage)** bằng video UAV độc lập ở giai đoạn kiểm thử Tuần 3.

---

## 2. Trích xuất khung hình & Hạ tầng gán nhãn CVAT

### 2.1 Phân chia khung hình trích xuất (`tools/extract_custom_frames.py`)

Từ video gốc `visdrone_custom.mp4` (`1920 × 1080`, `30.0 FPS`, `5,746` khung hình, `191.53s`), công cụ trích xuất với bước nhảy `stride = 11` (`~2.73 FPS`), loại trừ `178` khung hình vùng đệm (`132s–135s` và `152s–155s`), thu được **`508` ảnh** quản lý qua `6` Jobs trên CVAT (khi huấn luyện vòng Active Learning, toàn bộ `508` ảnh từ cùng video được quy hoạch về miền dữ liệu nguồn của `visdrone_custom.mp4` và tách riêng video mới để kiểm thử độc lập chống rò rỉ):

| Phân đoạn trên CVAT | Khung thời gian | Frame gốc | Số ảnh | Phân chia Job trên CVAT |
| :--- | :---: | :---: | :---: | :--- |
| Task 5 (`train`) | `0.0s – 132.0s` | `1 – 3961` | **`361`** | Job 21 (`f=0..99`), Job 22 (`f=100..199`), Job 23 (`f=200..299`), Job 24 (`f=300..360`) |
| Task 6 (`val`) | `135.0s – 151.87s` | `4051 – 4557` | **`47`** | Job 25 (`f=0..46`) |
| Task 7 (`test`) | `155.0s – 191.3s` | `4651 – 5740` | **`100`** | Job 26 (`f=0..99`) |
| **Tổng cộng** | — | — | **`508`** | **6 Jobs — đã xuất & kiểm định sạch 100%** |

### 2.2 Quy trình gán nhãn bán tự động & xuất dữ liệu (Human-in-the-Loop)

```mermaid
flowchart LR
    A["visdrone_custom.mp4 (5,746 frames)"] --> B["extract_custom_frames.py (stride=11, 508 ảnh)"]
    B --> C["CVAT Local Docker (Job 21..26)"]
    C --> D["prelabel_cvat_jobs.py (Pretrained / Active Learning + Tiling + CMC)"]
    D --> E["Rà soát thủ công trên CVAT + Homography Propagation"]
    E --> F["export_cvat_to_yolo.py (Backup JSON + YOLO .txt + MOT gt.txt + QA)"]
    F -. "Active Learning (--custom-weights)" .-> D
```

- **An toàn dữ liệu 2 lớp:** Toàn bộ dữ liệu CVAT nằm trên Docker Volumes (`cvat_cvat_db`, `cvat_cvat_data`), có hướng dẫn vận hành tại [docs/cvat/README.md](../cvat/README.md), đồng thời được sao lưu định kỳ cả snapshot JSON lẫn tệp dump PostgreSQL (`pg_dump`).
- **Minh họa kiểm thử hộp bao mẫu:** [outputs/gt_preview/frame_0001_gt.jpg](../../outputs/gt_preview/frame_0001_gt.jpg).

---

## 3. Kết quả kiểm định & xuất toàn bộ `508` khung hình Ground Truth

Đối chiếu trực tiếp từ báo cáo xuất cuối cùng `data/processed/visdrone_custom/export_summary.json` (`snapshot_20261228_222524`):

### 3.1 Tổng hợp chất lượng theo phân đoạn

| Phân đoạn | Số ảnh xuất | Tổng box 6 lớp | Trung bình / frame | Vùng `ignore` | Vật thể nhỏ `<32×32 px` | Box vượt biên / rỗng | Trùng lặp `IoU ≥ 0.85` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` (Job 21–24) | `361 / 361` | `21,143` | `58.57` | `7` | `12,107` (`57.26%`) | `0 / 0` | **`0`** |
| `val` (Job 25) | `47 / 47` | `4,648` | `98.89` | `0` | `2,316` (`49.83%`) | `0 / 0` | **`0`** |
| `test` (Job 26) | `100 / 100` | `7,563` | `75.63` | `59` | `3,470` (`45.88%`) | `0 / 0` | **`0`** |
| **Tổng cộng** | **`508 / 508`** | **`33,354`** | **`65.66`** | **`66`** | **`17,893` (`53.65%`)** | **`0 / 0`** | **`0`** |

### 3.2 Phân bố chi tiết 6 lớp trên toàn bộ `508` ảnh

| Class ID | Tên nhãn | `train` (`361` ảnh) | `val` (`47` ảnh) | `test` (`100` ảnh) | **Tổng box (`508` ảnh)** | Tỷ trọng |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `person` | `8,795` | `2,925` | `3,322` | **`15,042`** | `45.10%` |
| `2` | `motorbike` | `5,234` | `1,271` | `3,242` | **`9,747`** | `29.22%` |
| `1` | `boat` | `5,831` | `445` | `853` | **`7,129`** | `21.37%` |
| `4` | `truck` | `1,055` | `7` | `117` | **`1,179`** | `3.53%` |
| `5` | `car` | `172` | `0` | `27` | **`199`** | `0.60%` |
| `3` | `bicycle` | `56` | `0` | `2` | **`58`** | `0.17%` |

### 3.3 Các nhóm lỗi nhãn trọng yếu đã sửa triệt để trong Tuần 2

1. **Job 21 & Job 22 (đầu cầu cảng & đường phố):**
   - Đồng bộ & chống giật cho cụm `13` track tàu cá và xe tải từ mốc chuẩn Frame 43/49 (`0` bước nhảy nội bộ `> 5 px`), nối liền `8` track sang Job 22, xóa `12` track auto trùng.
   - Sửa đứt đoạn cặp người đi xe đạp (`#73/#75`), người đi bộ bị nhận trễ (`#110`, `#173`), bổ sung `6` track bỏ sót quanh Frame 90, sửa nhầm lớp `bicycle → motorbike` (`#1146`), bổ sung `2` ca nô (`#1150/#1151`), nắn khít `BOAT 74 (#1091)` và tách chuẩn người đang cúi ở `f=82..95` (`#3477`, sửa lỗi hoán đổi track `f=94→96`).
2. **Job 25 & Job 26 (nâng cấp Active Learning & rà soát cụm cuối cầu cảng):**
   - Nâng cấp Job 25 (`2,965` shapes rời → `334` tracks mượt) và Job 26 (`4,513` shapes rời → `525` tracks mượt) bằng trọng số fine-tune trung gian.
   - **Job 25:** xóa xe máy giả (người bưng rổ đỏ trên cầu thang `#3548` & xe đẩy `#3688/#3786`), kéo dài đủ `3` xe máy đỗ góc ảnh đến hết `f=46`.
   - **Job 26 (cụm thuyền neo dày đặc sát cầu cảng & hard-negatives):** tách chuẩn toàn bộ các cụm thuyền đỗ song song (`#3972/#3988`, `#4077/#4160/#4176`, cụm 3 thuyền `#4227/#4337/#4338`, cụm 4 thuyền `#4339/#4281/#4340/#4319` và 5 thuyền đầu mũi cầu cảng `#4310/#4341/#4302/#4309/#4342`), **đổi xe lu đỏ `#4298` từ `boat` → `ignore` (`59` khung hard-negative)**, bổ sung xe sedan đỏ cuối khung `f=99` (`#4314`), xóa toàn bộ hộp giả/trùng (`#4098`, `#4304`, `#4306`, `#4311`, `#4313`, `#4334`, `#4336`) đưa số cặp trùng lặp về **`0`**.

---

## 4. Phản hồi chuyên môn từ Giảng viên & Chuyển giao sang Tuần 3

1. **Ground Truth 100%:** Toàn bộ `508/508` khung hình đưa vào quy trình đều đã có nhãn GT hoàn chỉnh và được kiểm định tự động (phân biệt rõ với tính năng *QA job 5–10%* của CVAT).
2. **Chống Data Leakage (Video-level Split):** Toàn bộ `508` khung hình trích từ `visdrone_custom.mp4` chỉ đại diện cho **1 chuyến bay/bối cảnh duy nhất**; do đó bước đánh giá cuối cùng chống rò rỉ dữ liệu phải được thực hiện trên **video UAV độc lập hoàn toàn khác** (triển khai kiểm thử độc lập ở Tuần 3, ví dụ `Video1.mp4`).
3. **Bàn giao sang nhánh `feature/week_3`:**
   - Merge hoàn thiện `feature/week_2` → `main`.
   - Rẽ nhánh `feature/week_3` từ `main` để ghi nhận đầy đủ giai đoạn **Chấm mốc Baseline 6 lớp, Huấn luyện Fine-tune Detection 3 vòng (`v1 → v2_tuned → v3_al508`), Phân tích biến đổi trọng số, Kiểm thử độc lập `Video1.mp4` và Chuyển sang Tracking (`BoT-SORT`/`ByteTrack`)**.
