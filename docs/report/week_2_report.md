# Báo cáo Tiến độ Tuần 2 — Xây dựng Pipeline Gán Nhãn CVAT, Tạo Ground Truth 6 Lớp & Điều Chỉnh Chống Rò Rỉ Dữ Liệu

> **Nhánh phát triển:** `feature/week_2` (**Đang thực hiện — CHƯA merge vào `main`** do công tác gán nhãn Ground Truth chưa hoàn tất).
>
> **Ảnh chụp dữ liệu đối chiếu:** `data/processed/visdrone_custom/cvat_backups/snapshot_20261226_085159/` *(lưu cục bộ, không đẩy lên Git)* và `data/processed/visdrone_custom/extract_manifest.json`.

---

## 1. Mục tiêu & Tóm tắt trạng thái Tuần 2

Từ kết quả chạy thử Tuần 1 ([week_1_report.md](week_1_report.md)) cho thấy mô hình pretrained `yolo11m_visdrone` bỏ sót hoàn toàn tàu thuyền (`boat = 0`) và chịu suy hao mạnh trên vật thể nhỏ (`60.95% < 32×32 px`), Tuần 2 tập trung xây dựng bộ dữ liệu **Ground Truth (GT)** chuẩn cho bài toán UAV tùy chỉnh gồm **6 lớp** (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car` + `ignore`):

- **Đã hoàn thành:**
  1. Ban hành tài liệu quy ước gán nhãn 6 lớp ([labeling_guidelines_custom.md](Detection/labeling_guidelines_custom.md)) và cấu hình [configs/visdrone_custom.yaml](../../configs/visdrone_custom.yaml).
  2. Xây dựng công cụ trích xuất khung hình sạch [tools/extract_custom_frames.py](../../tools/extract_custom_frames.py) và xuất **`508` khung hình** (`1920×1080`, JPEG `95`) từ `visdrone_custom.mp4`.
  3. Triển khai hạ tầng **CVAT Local Docker** lưu trữ bền vững trên Docker Volumes (`cvat_cvat_db`, `cvat_cvat_data`), tạo sẵn các Task/Job và sao lưu định kỳ ra JSON cục bộ.
  4. Xây dựng bộ công cụ hỗ trợ gán nhãn bán tự động (*Human-in-the-loop*):
     - [tools/prelabel_cvat_jobs.py](../../tools/prelabel_cvat_jobs.py): kết hợp song song `yolo11m_visdrone.pt` + `yolo11s_coco.pt` (bổ sung lớp `boat`), suy luận cắt lát (`--tiled`), nối track có bù chuyển động camera (`--as-tracks`) và hỗ trợ **Active Learning** (`--custom-weights`).
     - [tools/propagate_cvat_tracks.py](../../tools/propagate_cvat_tracks.py): lan truyền hộp bao chuẩn từ khung hình mốc sang các khung lân cận bằng ma trận **Homography** (Optical Flow + RANSAC) kết hợp tinh chỉnh khớp mẫu (*Template Matching Refinement*).
  5. Tiến hành rà soát & sửa nhãn GT thủ công chuyên sâu trên **Job 21** (`85/118` track thủ công, `~2,244` hộp-khung) và khởi đầu **Job 22** (`9/302` track thủ công, `~803` hộp-khung, dọn `12` track auto trùng/rác).
  6. Tiếp thu góp ý chuyên môn quan trọng từ **Giảng viên hướng dẫn** về yêu cầu **100% Ground Truth** và **chống rò rỉ dữ liệu video (Data Leakage)**.
- **Đang dang dở (lý do giữ trên nhánh `feature/week_2` chưa merge `main`):**
  - Chưa hoàn tất kiểm duyệt thủ công nốt 33 track auto cuối của Job 21, Job 22–24 và cần bổ sung video UAV độc lập cho tập `Val`/`Test` theo góp ý Giảng viên.

---

## 2. Trích xuất khung hình & Hạ tầng gán nhãn CVAT

### 2.1 Kết quả trích xuất khung hình (`tools/extract_custom_frames.py`)

Từ video gốc `visdrone_custom.mp4` (`1920 × 1080`, `30.0 FPS`, `5,746` khung hình, `191.53s`), công cụ trích xuất với bước nhảy `stride = 11` (`~2.73 FPS`), chất lượng JPEG `95`, loại trừ `178` khung hình vùng đệm (`132s–135s` và `152s–155s`), thu được **`508` ảnh** tạm phân thành 3 phần (sẽ tái quy hoạch thành 1 split duy nhất sau khi có video độc lập theo Mục 4):

| Tập tạm thời (CVAT Task) | Khung thời gian | Frame gốc | Số ảnh xuất | Tỷ trọng | Phân chia Job trên CVAT |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `train` (Task 5) | `0.0s – 132.0s` | `1 – 3961` | **`361`** | `71.06%` | 4 jobs: Job 21 (`f=0..99`), Job 22 (`f=100..199`), Job 23 (`f=200..299`), Job 24 (`f=300..360`) |
| `val` (Task 6) | `135.0s – 151.87s` | `4051 – 4557` | **`47`** | `9.25%` | 1 job: Job 25 (`f=0..46`) |
| `test` (Task 7) | `155.0s – 191.3s` | `4651 – 5740` | **`100`** | `19.69%` | 1 job: Job 26 (`f=0..99`) |
| *Buffer loại bỏ* | `132–135s`, `152–155s` | — | *`178` bỏ* | — | Không đưa vào tập dữ liệu |
| **Tổng cộng** | — | — | **`508`** | **`100%`** | **6 jobs** |

### 2.2 Quy trình gán nhãn bán tự động (Human-in-the-Loop)

```mermaid
flowchart LR
    A["visdrone_custom.mp4 (5,746 frames)"] --> B["extract_custom_frames.py (stride=11, 508 ảnh)"]
    B --> C["CVAT Local Docker (6 Jobs: Job 21..26)"]
    C --> D["prelabel_cvat_jobs.py (YOLO11m + COCO + Tiling + CMC)"]
    D --> E["Rà soát tay trên CVAT + propagate_cvat_tracks.py (Homography)"]
    E --> F["Sao lưu JSON định kỳ (cvat_backups/snapshot_*)"]
    F -. "Active Learning (--custom-weights)" .-> D
```

- **Tích hợp lưu trữ an toàn:** Thư mục `.cvat/` đã được đưa vào `.gitignore` (tránh đẩy mã nguồn CVAT lên repo). Toàn bộ dữ liệu gán nhãn nằm bền vững trong Docker Named Volumes (`cvat_cvat_db`, `cvat_cvat_data`), đảm bảo tắt/mở Docker không mất dữ liệu (xem quy trình chi tiết tại [docs/cvat/README.md](../cvat/README.md)), đồng thời được backup thêm bản JSON cục bộ tại `data/processed/visdrone_custom/cvat_backups/`.
- **Minh họa kiểm thử hộp bao đầu tiên:** [outputs/gt_preview/frame_0001_gt.jpg](../../outputs/gt_preview/frame_0001_gt.jpg).

---

## 3. Tiến độ gán nhãn & Kiểm định Ground Truth thực tế

### 3.1 Bảng tổng hợp theo từng Job trên CVAT (đối chiếu `snapshot_20261226_085159`)

| CVAT Job | Phân đoạn | Số ảnh | Track / Shape Thủ công (`manual`) | Hộp-khung `manual` | Track / Shape Tự động (`auto`) | Trạng thái |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Job 21** | Train `f=0..99` | `100` | **`85` tracks** | **`~2,244`** | `33` tracks | Đang hoàn thiện (~72% tracks đã chuẩn hóa) |
| **Job 22** | Train `f=100..199` | `100` | **`9` tracks** | **`~803`** | `293` tracks | Đã nối cụm tàu/xe bến cảng & dọn 12 auto trùng |
| **Job 23** | Train `f=200..299` | `100` | `0` | `0` | `445` tracks | Đã pre-label tự động, chờ kiểm duyệt |
| **Job 24** | Train `f=300..360` | `61` | `0` | `0` | `193` tracks | Đã pre-label tự động, chờ kiểm duyệt |
| **Job 25** | Val `f=0..46` | `47` | `0` | `0` | `2,965` shapes | Đã pre-label, chờ tái quy hoạch theo Mục 4 |
| **Job 26** | Test `f=0..99` | `100` | `0` | `0` | `4,513` shapes | Đã pre-label, chờ tái quy hoạch theo Mục 4 |

**Phân bố 85 track thủ công đã chuẩn hóa trong Job 21:** `boat: 44` · `person: 23` · `motorbike: 10` · `truck: 6` · `bicycle: 1` · `ignore: 1`.  
**Phân bố 9 track thủ công khởi đầu trong Job 22:** `boat: 4` · `truck: 4` · `person: 1`.

### 3.2 Các nhóm lỗi nhãn / bám vết trọng yếu đã kiểm tra & khắc phục

Trong quá trình kiểm duyệt trực quan từng khung hình ở Job 21 & đầu Job 22, nhiều lỗi điển hình của mô hình pre-label và nội suy tuyến tính đã được phát hiện và sửa triệt để:

1. **Đồng bộ & chống giật cho cụm 13 track tàu cá và xe tải bến cảng (Job 21 & nối sang Job 22):**
   - Lấy mốc chuẩn **Frame 43 / Frame 49** do người dùng hiệu chỉnh khít nhất, lan truyền ngược (`f=29..48`) và xuôi (`f=50..199`) sang `source="manual"` cho toàn bộ 13 track (`#1114, #1135, #1130, #1131, #1132, #63, #71, #1113, #1112, #1111, #1110, #1103, #1100`).
   - Khắc phục triệt để bước nhảy `7–15 px` ở `f=48→49`, gai tọa độ tại `f=42` (`#1112`, `#1111`), rung ở `f=34` và che khuất tán cây thông (`#1103`), nhảy `+12 px` ở `f=73–74` (`#63`), điền kín keyframe bị khuyết (`#63`, `#71`) và bổ sung xe tải `#1135` ở `f=46..48`.
   - Kiểm chứng tự động đạt **0 bước nhảy nội bộ `> 5 px`** trên toàn đoạn `f=31..99` (ngoại trừ 4 mốc cắt viền phải khi vật thể thoát khung hình).
   - Nối liền mạch **8 track bến cảng** sang Job 22 (`f=100..199`) và xóa **12 track auto trùng lặp/rác**.
2. **Sửa lỗi đứt đoạn đối tượng nhỏ di chuyển nhanh (`f=66→67`, `f=88→95`):**
   - Nối liền cặp người đi xe đạp **`#73` (`bicycle`) & `#75` (`person`)** liên tục từ `f=59..80` (`outside@81`, `occluded@60`), chỉnh lệch nội suy ở `f=79`, xóa 2 track auto trùng đuôi (`#89`, `#90`).
   - Kéo dài người đi bộ **`#110`** bị nhận trễ (xuất hiện từ `f=88` nhưng auto chỉ thấy từ `f=92` và mất ở `f=95`) thành liên tục `f=84..99`.
   - Nối ngược người đi bộ **`#173`** ở Job 22 từ `f=107` về đầy đủ `f=100..129`.
3. **Bổ sung bỏ sót trên đoạn đường đông quanh Frame 90 & hiệu chỉnh nhầm lớp:**
   - Tạo mới **6 track thủ công** bị pre-label bỏ sót: người đi bộ `#1144` (`f=82..99`), cặp người & xe máy `#1145` + `#1146` (đã hiệu chỉnh lại nhãn từ `bicycle` → **`motorbike`**, `f=83..97`), người lái xe `#1147` (`f=82..95`), `#1148` và `#1149` (`f=82..99`), đồng thời kéo dài các xe `#108`, `#94`, `#112`, `#113`.
4. **Bổ sung & nắn khít hộp bao tàu thuyền (`boat`):**
   - Tạo mới 2 ca nô trắng xuất hiện ở cuối Job 21: **`#1150`** (`f=82..96`) và **`#1151`** (`f=88..96`).
   - Hiệu chỉnh lại hộp bao **BOAT 74 (`#1091`)** trên đoạn `f=9..70` (`outside@71`) ôm trọn thân tàu thay vì bị cắt khuyết ở `f=41..69`.

---

## 4. Phản hồi chuyên môn từ Giảng viên hướng dẫn & Điều chỉnh chiến lược dữ liệu

Trong Tuần 2, nhóm đã trao đổi trực tiếp với Giảng viên hướng dẫn và tiếp thu **2 yêu cầu mang tính bắt buộc về mặt học thuật**:

1. **Yêu cầu Ground Truth 100% cho toàn bộ ảnh huấn luyện & đánh giá:**
   - Nếu đưa `300` ảnh vào tập `Train` thì **toàn bộ cả `300` ảnh đều phải được gán nhãn & kiểm duyệt Ground Truth** (tương tự cho `Val` và `Test`).
   - Cần phân biệt rõ giữa **Ground Truth của bộ dữ liệu** (100% ảnh dùng để train/đánh giá) với tính năng *Ground Truth QA job (5–10%)* của phần mềm CVAT (chỉ dùng kiểm tra chéo chất lượng nhân sự dán nhãn).
2. **Cảnh báo nghiêm trọng về rò rỉ dữ liệu video (*Data Leakage*):**
   - Trong bài toán nhận dạng từ video UAV, các khung hình trên **cùng một video** có độ tương đồng rất cao về hậu cảnh (nhà xưởng, bờ kè, mặt đường), ánh sáng, góc máy và đặc biệt là các đối tượng tĩnh/di chuyển chậm (tàu đậu bến, xe đỗ ven đường).
   - Vì vậy, phương án cắt `visdrone_custom.mp4` thành 3 đoạn `train / val / test` (dù có vùng đệm 3 giây) **vẫn gây rò rỉ dữ liệu**, làm điểm số trên `Val` và `Test` cao giả tạo vì mô hình "học thuộc bối cảnh" thay vì tổng quát hóa.
   - **Hướng khắc phục bắt buộc:** Áp dụng **chia tập theo cấp độ video độc lập (*video-level split*)**:
     - Toàn bộ ảnh gán nhãn từ `visdrone_custom.mp4` chỉ thuộc **1 tập duy nhất** (khuyến nghị gom toàn bộ vào `Train`).
     - Bổ sung **tối thiểu 2 video UAV độc lập khác** (khác địa điểm hoặc chuyến bay, cùng miền bối cảnh có cả đường phố và tàu thuyền) để làm riêng `Val` và `Test` — hoặc kết hợp với tập chuẩn `VisDrone2019-VID` (`56/7/17` video độc lập) kèm video kiểm thử ngoài miền có lớp `boat`.

---

## 5. Vệ sinh mã nguồn & Kiểm thử tự động

Song song với công tác gán nhãn, đã rà soát dọn gọn mã nguồn cốt lõi (`src/uav_vod/`, `tests/`, `tools/export_snapshots.py`, `tools/prepare_visdrone_vid.py`, `tools/run_baseline_diagnostic.py`), bổ sung `.cvat/` vào `.gitignore` và duy trì toàn bộ `12/12` unit tests (`pytest -v`) vượt qua ổn định.

---

## 6. Kế hoạch hoàn thiện Tuần 2 & Chuyển giao sang Tuần 3

Do dữ liệu GT chưa hoàn tất, nhánh `feature/week_2` tiếp tục là nhánh làm việc chính với 4 bước ưu tiên tiếp theo:

1. **Hoàn tất kiểm duyệt Job 21 & Job 22:** Dọn nốt `33` track auto còn lại của Job 21 và kiểm duyệt Job 22 để có ngay **`~200` ảnh GT sạch**.
2. **Tăng tốc bằng Active Learning (`--custom-weights`):** Huấn luyện nhanh một mô hình trung gian (`YOLO11m`, 6 lớp) trên `~200` ảnh GT sạch đầu tiên, sau đó chạy lại `tools/prelabel_cvat_jobs.py --custom-weights <best.pt>` cho Job 23–24 để nâng mạnh độ chính xác nhãn gợi ý (đặc biệt lớp `boat` và đối tượng nhỏ), rút ngắn thời gian sửa tay.
3. **Bổ sung video độc lập chống Data Leakage:** Thu thập thêm **≥ 2 video UAV độc lập** cho tập `Val` và `Test` (hoặc tái bố trí toàn bộ `visdrone_custom.mp4` về `Train` và gán nhãn tập `Val`/`Test` trên video mới hoàn toàn tách biệt).
4. **Đóng gói dataset & Merge `feature/week_2` → `main`:** Xuất tập YOLO hoàn chỉnh, kiểm định cân bằng 6 lớp và độ sạch nhãn, sau đó mới merge `feature/week_2` vào `main` và bước sang **Tuần 3 (Huấn luyện Fine-tune Detection + Đánh giá định lượng & Tích hợp Tracking BoT-SORT/ByteTrack)**.
