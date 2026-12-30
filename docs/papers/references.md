# Danh mục 18 Bài báo Tham khảo (Detection, UAV VOD & MOT)

Toàn bộ 18 file PDF bản arXiv được lưu cục bộ trong `docs/papers/`, chia làm 2 thư mục: `Detection/` (`01`–`11`) và `Tracking/` (`12`–`18`).

---

## Nhóm 1 - Nền tảng Object Detection (`docs/papers/Detection/`)

1. **`01_Zou2023_Object_Detection_in_20_Years_Survey_1905.05055.pdf`**
   - *Object Detection in 20 Years: A Survey* (Zhengxia Zou et al., IEEE Proceedings 2023) | https://arxiv.org/abs/1905.05055
   - Tổng quan các nhánh detector (two-stage, one-stage, anchor-free), chỉ số đánh giá (IoU, AP, mAP) và bài toán vật thể nhỏ.

2. **`02_Carion2020_DETR_End_to_End_Object_Detection_2005.12872.pdf`**
   - *End-to-End Object Detection with Transformers (DETR)* (Nicolas Carion et al., ECCV 2020) | https://arxiv.org/abs/2005.12872
   - Đưa detection về bài toán dự đoán tập hợp bằng Transformer, ghép cặp Hungarian và sai số đếm (`cardinality error`), bỏ anchor và NMS.

3. **`03_Ge2021_YOLOX_Exceeding_YOLO_Series_2107.08430.pdf`**
   - *YOLOX: Exceeding YOLO Series in 2021* (Zheng Ge et al., 2021) | https://arxiv.org/abs/2107.08430
   - YOLO anchor-free, decoupled head, Mosaic/MixUp và SimOTA - nền tảng trực tiếp của YOLOV.

4. **`04_Akyon2022_SAHI_Small_Object_Detection_2202.06934.pdf`**
   - *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)* (Fatih Cagatay Akyon et al., ICIP 2022) | https://arxiv.org/abs/2202.06934
   - Cắt lát ảnh có chồng lấp khi suy luận và fine-tune để tăng Recall/AP cho vật thể nhỏ trên ảnh UAV.

---

## Nhóm 2 - Video Object Detection & Mô hình UAV (`docs/papers/Detection/`)

5. **`05_Shi2023_YOLOV_Video_Object_Detection_2208.09686.pdf`**
   - *YOLOV: Making Still Image Object Detectors Great at Video Object Detection* (Yuheng Shi et al., AAAI 2023) | https://arxiv.org/abs/2208.09686 | https://github.com/YuHengsss/YOLOV
   - Tổng hợp đặc trưng nhiều khung hình bằng Self-Attention trên nền YOLOX để giảm lỗi do mờ chuyển động và che khuất.

6. **`06_Zhang2025_UAV_DETR_2501.01855.pdf`**
   - *UAV-DETR: Efficient End-to-End Object Detection for Unmanned Aerial Vehicle Imagery* (Huaxiang Zhang et al., 2025) | https://arxiv.org/abs/2501.01855 | https://github.com/ValiantDiligent/UAV-DETR
   - Cải tiến RT-DETR cho ảnh UAV bằng hợp nhất đa tỉ lệ tăng cường miền tần số (FFT) và Inner-SIoU Loss.

7. **`07_Wang2026_Ego_Motion_Dual_Interval_UAV_VOD_2605.22605.pdf`**
   - *Decoupling Ego-Motion from Target Dynamics via Dual-Interval Motion Cues for UAV Detection* (Liuyang Wang, Feitian Zhang, 2026) | https://arxiv.org/abs/2605.22605
   - Bù chuyển động drone bằng Homography (GMC) và tiêm mặt nạ chuyển động 2 khoảng thời gian ($k=1, 5$) vào YOLOv8n.

---

## Nhóm 3 - Bộ dữ liệu & Benchmark UAV (`docs/papers/Detection/`)

8. **`08_Zhu2021_VisDrone_Detection_Tracking_TPAMI_2001.06303.pdf`**
   - *Detection and Tracking Meet Drones Challenge* (Pengfei Zhu et al., IEEE TPAMI 2021) | https://arxiv.org/abs/2001.06303 | https://github.com/VisDrone/VisDrone-Dataset
   - Bài báo gốc của bộ benchmark **VisDrone** (DET, VID, SOT, MOT) và quy chuẩn `ignored_regions`, `AR@500`.

9. **`09_Du2018_UAVDT_Benchmark_1804.00518.pdf`**
   - *The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking (UAVDT)* (Dawei Du et al., ECCV 2018) | https://arxiv.org/abs/1804.00518 | https://doi.org/10.5281/zenodo.14575517
   - Bộ video UAV giao thông với 14 thuộc tính bay (độ cao, góc quay, thời tiết, che khuất).

10. **`10_Varga2022_SeaDronesSee_Maritime_UAV_2105.01922.pdf`**
    - *SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water* (Leon Amadeus Varga et al., WACV 2022) | https://arxiv.org/abs/2105.01922 | https://github.com/Ben93kie/SeaDronesSee
    - Bộ dữ liệu UAV 4K+ trên biển nhận diện người bơi và tàu thuyền kèm metadata độ cao/góc gimbal.

11. **`11_Bozcan2020_AU_AIR_Multimodal_UAV_2001.11737.pdf`**
    - *AU-AIR: A Multi-modal Unmanned Aerial Vehicle Dataset for Low Altitude Traffic Surveillance* (Ilker Bozcan, Erdal Kayacan, ICRA 2020) | https://arxiv.org/abs/2001.11737 | https://bozcani.github.io/auairdataset
    - Video UAV tầm thấp đồng bộ với GPS, độ cao, vận tốc và IMU.

---

## Nhóm 4 - Kalman Filter & Multi-Object Tracking (`docs/papers/Tracking/`)

12. **`12_Pei2019_Elementary_Introduction_Kalman_Filtering_1710.04055.pdf`**
    - *An Elementary Introduction to Kalman Filtering* (Yan Pei et al., Communications of the ACM 2019) | https://arxiv.org/abs/1710.04055
    - Nền tảng toán học bộ lọc Kalman: chu trình Predict–Update và vai trò của $F, H, P, Q, R, K$.

13. **`13_Bewley2016_SORT_Simple_Online_Realtime_Tracking_1602.00763.pdf`**
    - *Simple Online and Realtime Tracking (SORT)* (Alex Bewley et al., ICIP 2016) | https://arxiv.org/abs/1602.00763
    - Tracker nền tảng: Kalman Filter 7 chiều + thuật toán Hungarian theo IoU.

14. **`14_Wojke2017_DeepSORT_Deep_Association_Metric_1703.07402.pdf`**
    - *Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT)* (Nicolai Wojke et al., ICIP 2017) | https://arxiv.org/abs/1703.07402
    - Mở rộng SORT bằng khoảng cách Mahalanobis + đặc trưng ngoại hình Re-ID (Cosine) và Matching Cascade để giảm nhảy ID.

15. **`15_Zhang2022_ByteTrack_Associating_Every_Detection_Box_2110.06864.pdf`**
    - *ByteTrack: Multi-Object Tracking by Associating Every Detection Box* (Yifu Zhang et al., ECCV 2022) | https://arxiv.org/abs/2110.06864 | https://github.com/ifzhang/ByteTrack
    - Ghép cặp 2 tầng tận dụng cả các box điểm tin cậy thấp để giữ ID khi vật bị mờ hoặc che khuất một phần.

16. **`16_Cao2023_OC_SORT_Observation_Centric_SORT_2203.14360.pdf`**
    - *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking (OC-SORT)* (Jinkun Cao et al., CVPR 2023) | https://arxiv.org/abs/2203.14360 | https://github.com/noahcao/OC_SORT
    - Giảm sai số trôi Kalman khi vật đổi hướng hoặc khuất lâu bằng 3 bước `ORU`, `OCM`, `OCR`.

17. **`17_Aharon2022_BoT_SORT_Robust_Associations_MOT_2206.14651.pdf`**
    - *BoT-SORT: Robust Associations Multi-Pedestrian Tracking* (Nir Aharon et al., 2022) | https://arxiv.org/abs/2206.14651 | https://github.com/NirAharon/BoT-SORT
    - Cải tiến vector trạng thái Kalman 8 chiều, thêm **bù chuyển động camera (CMC)** cho UAV/camera di động và tích hợp sẵn trong Ultralytics YOLO11.

18. **`18_Luiten2021_HOTA_Higher_Order_Tracking_Accuracy_2009.07736.pdf`**
    - *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking* (Jonathon Luiten et al., IJCV 2021) | https://arxiv.org/abs/2009.07736 | https://github.com/JonathonLuiten/TrackEval
    - Đề xuất thước đo MOT **HOTA** tách rõ chất lượng phát hiện (`DetA`), giữ ID (`AssA`) và định vị (`LocA`).

---

## Tài liệu bổ sung (không có bản PDF mở trên arXiv)
- **STDnet-ST:** B. Bosquet et al., *"STDnet-ST: Spatio-temporal ConvNet for small object detection"*, *Pattern Recognition*, Vol. 116 (2021).
- **Kalman (1960):** R. E. Kalman, *"A New Approach to Linear Filtering and Prediction Problems"*, *Trans. ASME–J. Basic Eng.*, Vol. 82 (1960), pp. 35–45.
- **CLEAR MOT (2008):** K. Bernardin, R. Stiefelhagen, *"Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics"*, *EURASIP J. Image Video Process.* (2008).
