# Weights Directory

- **`pretrained/`**: Các trọng số YOLO11 pretrained sẵn có trong dự án (khai báo tại [configs/models.yaml](../configs/models.yaml)):
  - `yolo11s_coco.pt` — YOLO11s pretrained trên COCO (`imgsz=640`, `9.46M` tham số) — **khớp đủ cả 6 lớp** (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car`) của `visdrone_custom.mp4`.
  - `yolo11m_visdrone.pt` — YOLO11m pretrained trên VisDrone (`imgsz=1280`, `20.06M` tham số, tối ưu góc nhìn UAV, không có lớp `boat`).
  - `yolo11n_visdrone.pt` — YOLO11n nhẹ pretrained trên VisDrone (`imgsz=1280`, `2.59M` tham số).
- **`trained/`**: Trên nhánh `main` hiện chỉ theo dõi trọng số pretrained; quá trình huấn luyện Fine-tune Detection (`v1 → v2_tuned → v3_al508`) đang được phát triển trên nhánh [`feature/week_3`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/tree/feature/week_3) *(các tệp checkpoint `*.pt` nặng lưu cục bộ, không đẩy lên Git)*.
