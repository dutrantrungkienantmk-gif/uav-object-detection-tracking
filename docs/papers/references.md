# Danh mục bài báo khoa học — Object Detection, UAV VOD & Multi-Object Tracking

> Toàn bộ 18 file PDF bản truy cập mở (arXiv) đã được tải về cục bộ trong `docs/papers/` (được `.gitignore` bỏ qua khi đẩy Git), chia gọn thành 2 thư mục **`Detection/`** (`01`–`11`) và **`Tracking/`** (`12`–`18`).

---

## Nhóm 1 — Nền tảng & Tổng quan Object Detection (`docs/papers/Detection/`)

1. **`01_Zou2023_Object_Detection_in_20_Years_Survey_1905.05055.pdf`**
   - **Tên bài:** *Object Detection in 20 Years: A Survey* (Zhengxia Zou et al., IEEE Proceedings 2023)
   - **arXiv:** https://arxiv.org/abs/1905.05055
   - **Trọng tâm:** Tổng quan lịch sử Object Detection (two-stage, one-stage, anchor-free), bộ chỉ số đánh giá (IoU, AP, mAP), và bài toán vật thể nhỏ/đa tỉ lệ.

2. **`02_Carion2020_DETR_End_to_End_Object_Detection_2005.12872.pdf`**
   - **Tên bài:** *End-to-End Object Detection with Transformers (DETR)* (Nicolas Carion et al., ECCV 2020)
   - **arXiv:** https://arxiv.org/abs/2005.12872
   - **Trọng tâm:** Định nghĩa bài toán phát hiện đối tượng như dự đoán tập hợp (set prediction), ghép cặp Hungarian và hàm mất mát đếm số lượng (`cardinality error`).

3. **`03_Ge2021_YOLOX_Exceeding_YOLO_Series_2107.08430.pdf`**
   - **Tên bài:** *YOLOX: Exceeding YOLO Series in 2021* (Zheng Ge et al., 2021)
   - **arXiv:** https://arxiv.org/abs/2107.08430
   - **Trọng tâm:** Kiến trúc YOLO anchor-free, decoupled head và SimOTA — là nền tảng trực tiếp của mô hình Video Object Detection `YOLOV`.

4. **`04_Akyon2022_SAHI_Small_Object_Detection_2202.06934.pdf`**
   - **Tên bài:** *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)* (Fatih Cagatay Akyon et al., ICIP 2022)
   - **arXiv:** https://arxiv.org/abs/2202.06934
   - **Trọng tâm:** Kỹ thuật cắt lát ảnh suy luận và tinh chỉnh giúp tăng mạnh Recall/AP cho vật thể siêu nhỏ trên ảnh/video drone (đánh giá trên VisDrone).

---

## Nhóm 2 — Video Object Detection & Mô hình chuyên biệt cho UAV/Drone (`docs/papers/Detection/`)

5. **`05_Shi2023_YOLOV_Video_Object_Detection_2208.09686.pdf`**
   - **Tên bài:** *YOLOV: Making Still Image Object Detectors Great at Video Object Detection* (Yuheng Shi, Naiyan Wang, Xiaojie Guo, AAAI 2023)
   - **arXiv:** https://arxiv.org/abs/2208.09686 | **Repo:** https://github.com/YuHengsss/YOLOV
   - **Trọng tâm:** Tổng hợp đặc trưng theo thời gian (temporal feature aggregation) trên nền YOLOX để xử lý mờ chuyển động và che khuất trong video với tốc độ cao.

6. **`06_Zhang2025_UAV_DETR_2501.01855.pdf`**
   - **Tên bài:** *UAV-DETR: Efficient End-to-End Object Detection for Unmanned Aerial Vehicle Imagery* (Huaxiang Zhang et al., 2025)
   - **arXiv:** https://arxiv.org/abs/2501.01855 | **Repo:** https://github.com/ValiantDiligent/UAV-DETR
   - **Trọng tâm:** Mô hình DETR end-to-end tối ưu riêng cho góc nhìn UAV bằng hợp nhất đặc trưng đa tỉ lệ và tăng cường miền tần số.

7. **`07_Wang2026_Ego_Motion_Dual_Interval_UAV_VOD_2605.22605.pdf`**
   - **Tên bài:** *Decoupling Ego-Motion from Target Dynamics via Dual-Interval Motion Cues for UAV Detection* (Liuyang Wang, Feitian Zhang, 2026)
   - **arXiv:** https://arxiv.org/abs/2605.22605
   - **Trọng tâm:** Bù chuyển động toàn cục của drone (GMC/homography) kết hợp trích xuất tín hiệu chuyển động 2 khoảng thời gian và Motion-Guided Attention trên VisDrone-VID.

---

## Nhóm 3 — Benchmark & Tập dữ liệu Video Drone/UAV (`docs/papers/Detection/`)

8. **`08_Zhu2021_VisDrone_Detection_Tracking_TPAMI_2001.06303.pdf`**
   - **Tên bài:** *Detection and Tracking Meet Drones Challenge* (Pengfei Zhu et al., IEEE TPAMI)
   - **arXiv:** https://arxiv.org/abs/2001.06303 | **Repo:** https://github.com/VisDrone/VisDrone-Dataset
   - **Trọng tâm:** Bài báo chuẩn của bộ dữ liệu **VisDrone** (DET, VID, SOT, MOT), phân tích chi tiết thách thức và tiêu chí đánh giá trên video drone.

9. **`09_Du2018_UAVDT_Benchmark_1804.00518.pdf`**
   - **Tên bài:** *The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking (UAVDT)* (Dawei Du et al., ECCV 2018)
   - **arXiv:** https://arxiv.org/abs/1804.00518 | **Zenodo:** https://doi.org/10.5281/zenodo.14575517
   - **Trọng tâm:** Tập dữ liệu video drone giám sát phương tiện giao thông với điều kiện thời tiết, ánh sáng, độ cao và góc quay đa dạng.

10. **`10_Varga2022_SeaDronesSee_Maritime_UAV_2105.01922.pdf`**
    - **Tên bài:** *SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water* (Leon Amadeus Varga et al., WACV 2022)
    - **arXiv:** https://arxiv.org/abs/2105.01922 | **Repo:** https://github.com/Ben93kie/SeaDronesSee
    - **Trọng tâm:** Benchmark phát hiện & theo dõi người và tàu thuyền trên biển từ UAV phục vụ tìm kiếm cứu nạn (kèm metadata độ cao/góc máy).

11. **`11_Bozcan2020_AU_AIR_Multimodal_UAV_2001.11737.pdf`**
    - **Tên bài:** *AU-AIR: A Multi-modal Unmanned Aerial Vehicle Dataset for Low Altitude Traffic Surveillance* (Ilker Bozcan, Erdal Kayacan, ICRA 2020)
    - **arXiv:** https://arxiv.org/abs/2001.11737 | **Trang dự án:** https://bozcani.github.io/auairdataset
    - **Trọng tâm:** Tập video UAV độ cao thấp kết hợp dữ liệu cảm biến bay (GPS, độ cao, vận tốc, IMU) và đánh giá detector nhẹ cho thiết bị nhúng.

---

## Nhóm 4 — Kalman Filter, Truy vết Đa đối tượng (MOT) & Giữ Nhất quán ID (`docs/papers/Tracking/`)

12. **`12_Pei2019_Elementary_Introduction_Kalman_Filtering_1710.04055.pdf`**
    - **Tên bài:** *An Elementary Introduction to Kalman Filtering* (Yan Pei, Swarnendu Biswas, Donald S. Fussell, Keshav Pingali, Communications of the ACM 2019)
    - **arXiv:** https://arxiv.org/abs/1710.04055
    - **Trọng tâm:** Nền tảng toán học trực quan và đầy đủ về bộ lọc Kalman (chu trình Predict–Update, ma trận chuyển trạng thái $F$, hiệp phương sai $P$, nhiễu quá trình $Q$, nhiễu đo $R$, Kalman Gain $K$) dùng cho bài toán ước lượng và bám quỹ đạo đối tượng.

13. **`13_Bewley2016_SORT_Simple_Online_Realtime_Tracking_1602.00763.pdf`**
    - **Tên bài:** *Simple Online and Realtime Tracking (SORT)* (Alex Bewley, Zongyuan Ge, Lionel Ott, Fabio Ramos, Ben Upcroft, ICIP 2016)
    - **arXiv:** https://arxiv.org/abs/1602.00763
    - **Trọng tâm:** Thuật toán nền tảng theo trường phái Tracking-by-Detection kết hợp **Kalman Filter** (mô hình vận tốc tuyến tính 7 chiều) và **thuật toán Hungarian** theo chi phí IoU để duy trì ID đối tượng qua các khung hình ở tốc độ thời gian thực.

14. **`14_Wojke2017_DeepSORT_Deep_Association_Metric_1703.07402.pdf`**
    - **Tên bài:** *Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT)* (Nicolai Wojke, Alex Bewley, Dietrich Paulus, ICIP 2017)
    - **arXiv:** https://arxiv.org/abs/1703.07402
    - **Trọng tâm:** Mở rộng SORT bằng khoảng cách **Mahalanobis** (ràng buộc chuyển động Kalman) kết hợp **đặc trưng ngoại hình Re-ID (Cosine distance)** và **Matching Cascade**, giảm mạnh lỗi nhảy ID (`IDSW`) khi đối tượng bị che khuất lâu.

15. **`15_Zhang2022_ByteTrack_Associating_Every_Detection_Box_2110.06864.pdf`**
    - **Tên bài:** *ByteTrack: Multi-Object Tracking by Associating Every Detection Box* (Yifu Zhang et al., ECCV 2022)
    - **arXiv:** https://arxiv.org/abs/2110.06864 | **Repo:** https://github.com/ifzhang/ByteTrack
    - **Trọng tâm:** Giải pháp ghép cặp Kalman **2 tầng** tận dụng cả các box có độ tin cậy thấp (do mờ chuyển động/che khuất) thay vì vứt bỏ sớm, giúp giữ nguyên ID cũ và phục hồi các đối tượng bị khuất một phần với tốc độ rất cao.

16. **`16_Cao2023_OC_SORT_Observation_Centric_SORT_2203.14360.pdf`**
    - **Tên bài:** *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking (OC-SORT)* (Jinkun Cao et al., CVPR 2023)
    - **arXiv:** https://arxiv.org/abs/2203.14360 | **Repo:** https://github.com/noahcao/OC_SORT
    - **Trọng tâm:** Khắc phục sai số tích lũy của Kalman Filter khi vật thể di chuyển phi tuyến hoặc bị che khuất bằng 3 cơ chế lấy quan sát làm trung tâm: **ORU** (Re-Update), **OCM** (Momentum) và **OCR** (Recovery).

17. **`17_Aharon2022_BoT_SORT_Robust_Associations_MOT_2206.14651.pdf`**
    - **Tên bài:** *BoT-SORT: Robust Associations Multi-Pedestrian Tracking* (Nir Aharon, Roy Orfaig, Ben-Zion Bobrovsky, 2022)
    - **arXiv:** https://arxiv.org/abs/2206.14651 | **Repo:** https://github.com/NirAharon/BoT-SORT
    - **Trọng tâm:** Cải tiến trực tiếp vector trạng thái Kalman Filter (`[xc, yc, w, h, vx, vy, vw, vh]`), bổ sung **Bù chuyển động camera (CMC)** để chống nhảy ID trên camera di chuyển/UAV và hợp nhất IoU–ReID (được tích hợp mặc định trong Ultralytics YOLO11).

18. **`18_Luiten2021_HOTA_Higher_Order_Tracking_Accuracy_2009.07736.pdf`**
    - **Tên bài:** *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking* (Jonathon Luiten et al., IJCV 2021)
    - **arXiv:** https://arxiv.org/abs/2009.07736 | **Repo:** https://github.com/JonathonLuiten/TrackEval
    - **Trọng tâm:** Xây dựng thước đo chuẩn hiện đại **HOTA** phân rã thành **DetA** (độ chính xác phát hiện), **AssA** (độ chính xác liên kết giữ ID) và **LocA** (độ chính xác định vị), đồng thời phân tích sâu hạn chế của `MOTA` và `IDF1`.

---

## Bài báo bổ sung (không có bản PDF mở trên arXiv — đọc qua tạp chí / thư viện trường)
- **STDnet-ST:** Brais Bosquet, Manuel Mucientes, Víctor Manuel Brea, *"STDnet-ST: Spatio-temporal ConvNet for small object detection"*, *Pattern Recognition*, Vol. 116 (2021), 107929.
- **Kalman (1960):** R. E. Kalman, *"A New Approach to Linear Filtering and Prediction Problems"*, *Transactions of the ASME–Journal of Basic Engineering*, Vol. 82 (1960), pp. 35–45.
- **CLEAR MOT (2008):** Keni Bernardin, Rainer Stiefelhagen, *"Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics"*, *EURASIP Journal on Image and Video Processing* (2008).
