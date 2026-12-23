# Weights Directory

- **`pretrained/`**: Các trọng số YOLO11 pretrained dùng cho đánh giá baseline và khởi tạo fine-tuning (khai báo tại [configs/models.yaml](../configs/models.yaml)):
  - `yolo11m_visdrone.pt` — YOLO11m pretrained trên VisDrone (`imgsz=1280`, `20.06M` tham số).
  - `yolo11n_visdrone.pt` — YOLO11n nhẹ pretrained trên VisDrone (`imgsz=1280`, `2.59M` tham số).
  - `yolo11s_coco.pt` — YOLO11s pretrained trên COCO (`imgsz=640`, `9.46M` tham số).
- **`trained/`**: Tự động tạo để lưu checkpoint tốt nhất sau khi huấn luyện trên VisDrone-VID.
