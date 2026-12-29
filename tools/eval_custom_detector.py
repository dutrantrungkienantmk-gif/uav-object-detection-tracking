from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uav_vod.metrics.detection import VideoEvaluationAccumulator, evaluate_frame


CLASS_MAPS: Dict[str, Dict[int, int]] = {
    "custom": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
    # VisDrone 11-class -> custom 6-class (pedestrian/people->person, bicycle->bicycle, car->car, truck->truck, motor->motorbike)
    "visdrone": {0: 0, 1: 0, 2: 3, 3: 5, 5: 4, 9: 2},
    # COCO 80-class -> custom 6-class (person, boat, motorcycle->motorbike, bicycle, truck, car)
    "coco": {0: 0, 8: 1, 3: 2, 1: 3, 7: 4, 2: 5},
}


def _load_yolo_gt(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    boxes: List[List[float]] = []
    classes: List[int] = []
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        cid = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        x1 = (cx - bw * 0.5) * w
        y1 = (cy - bh * 0.5) * h
        x2 = (cx + bw * 0.5) * w
        y2 = (cy + bh * 0.5) * h
        boxes.append([x1, y1, x2, y2])
        classes.append(cid)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int64)


def _resolve_images(source: Path) -> List[Path]:
    if source.is_file():
        return [Path(ln.strip()) for ln in source.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if source.is_dir():
        return sorted(source.glob("*.jpg"))
    raise FileNotFoundError(f"Image source not found: {source}")


def _label_path_for_image(img_path: Path) -> Path:
    return img_path.parent.parent / "labels" / f"{img_path.stem}.txt"


def _load_ignore_regions(img_paths: List[Path]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    checked_dirs = set()
    for p in img_paths:
        split_dir = p.parent.parent
        if split_dir in checked_dirs:
            continue
        checked_dirs.add(split_dir)
        ign_file = split_dir / "ignore_regions.json"
        if ign_file.exists():
            raw = json.loads(ign_file.read_text(encoding="utf-8"))
            for fname, items in raw.items():
                boxes = [it["bbox_xyxy"] for it in items if "bbox_xyxy" in it]
                if boxes:
                    out[fname] = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO detector on visdrone_custom 6-class GT.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--class-map", type=str, default="custom", choices=["custom", "visdrone", "coco"])
    parser.add_argument("--source", type=Path, required=True, help="Image directory or .txt image list")
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/visdrone_custom.yaml"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25, help="Operating point confidence threshold")
    parser.add_argument("--map-conf", type=float, default=0.001, help="Low confidence threshold for standard mAP@50")
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--eval-iou", type=float, default=0.50)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ds_cfg = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    names = [str(ds_cfg["names"][i]) for i in sorted(ds_cfg["names"].keys())]
    cmap = CLASS_MAPS[args.class_map]

    img_paths = _resolve_images(args.source)
    if not img_paths:
        raise RuntimeError(f"No images found from {args.source}")
    ignore_map = _load_ignore_regions(img_paths)

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = bool(args.half and torch.cuda.is_available())
    model = YOLO(str(args.weights))

    # Warmup
    first_img = cv2.imread(str(img_paths[0]))
    _ = model.predict(first_img, imgsz=args.imgsz, conf=args.map_conf, iou=args.nms_iou, max_det=args.max_det, device=device, half=use_half, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    acc_op = VideoEvaluationAccumulator(names, iou_threshold=args.eval_iou)
    acc_map = VideoEvaluationAccumulator(names, iou_threshold=args.eval_iou)
    det_times_ms: List[float] = []

    for frame_idx, img_path in enumerate(img_paths, 1):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_boxes, gt_classes = _load_yolo_gt(_label_path_for_image(img_path), w, h)
        ign_boxes: Optional[np.ndarray] = ignore_map.get(img_path.name)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(
            img,
            imgsz=args.imgsz,
            conf=args.map_conf,
            iou=args.nms_iou,
            max_det=args.max_det,
            device=device,
            half=use_half,
            verbose=False,
        )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        det_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if res.boxes is not None and len(res.boxes) > 0:
            raw_boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            raw_cls = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
            raw_scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
            keep = [i for i, c in enumerate(raw_cls) if int(c) in cmap]
            if keep:
                pred_boxes = raw_boxes[keep]
                pred_classes = np.asarray([cmap[int(raw_cls[i])] for i in keep], dtype=np.int64)
                pred_scores = raw_scores[keep]
            else:
                pred_boxes = np.zeros((0, 4), dtype=np.float32)
                pred_classes = np.zeros((0,), dtype=np.int64)
                pred_scores = np.zeros((0,), dtype=np.float32)
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_classes = np.zeros((0,), dtype=np.int64)
            pred_scores = np.zeros((0,), dtype=np.float32)

        # Standard mAP@50 pass (conf >= map_conf)
        r_map = evaluate_frame(
            frame_idx, pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes,
            ignored_regions=ign_boxes, iou_threshold=args.eval_iou,
        )
        acc_map.add_frame(r_map, pred_classes, pred_scores, gt_boxes, gt_classes)

        # Operating-point pass (conf >= conf)
        op_mask = pred_scores >= args.conf
        pb_op = pred_boxes[op_mask]
        pc_op = pred_classes[op_mask]
        ps_op = pred_scores[op_mask]
        r_op = evaluate_frame(
            frame_idx, pb_op, pc_op, ps_op, gt_boxes, gt_classes,
            ignored_regions=ign_boxes, iou_threshold=args.eval_iou,
        )
        acc_op.add_frame(r_op, pc_op, ps_op, gt_boxes, gt_classes)

    sum_op = acc_op.summarize()
    sum_map = acc_map.summarize()

    # Merge standard AP@50 from low-conf pass into operating-point summary
    merged = dict(sum_op)
    merged["weights"] = str(args.weights)
    merged["class_map"] = args.class_map
    merged["source"] = str(args.source)
    merged["imgsz"] = args.imgsz
    merged["conf_operating_point"] = args.conf
    merged["map_conf_threshold"] = args.map_conf
    merged["nms_iou"] = args.nms_iou
    merged["max_det"] = args.max_det
    merged["map50_at_operating_conf"] = sum_op["map50"]
    merged["map50"] = sum_map["map50"]
    merged["avg_det_ms"] = round(float(np.mean(det_times_ms)), 2)
    merged["fps_det"] = round(1000.0 / max(float(np.mean(det_times_ms)), 1e-6), 1)
    for cname in names:
        merged["per_class"][cname]["ap50_at_operating_conf"] = merged["per_class"][cname]["ap50"]
        merged["per_class"][cname]["ap50"] = sum_map["per_class"][cname]["ap50"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "summary.json"
    out_json.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== Eval Summary: {args.weights.name} ({args.class_map}) on {len(img_paths)} images ===")
    print(
        f"mAP@50={merged['map50']:.4f} | P={merged['precision']:.4f} R={merged['recall']:.4f} "
        f"F1={merged['f1_score']:.4f} | SmallRec={merged['small_object_recall']:.4f} | "
        f"FPS_det={merged['fps_det']}"
    )
    print(f"TP={merged['tp']} FP={merged['fp']} ({merged['fp_breakdown']}) FN={merged['fn']} ({merged['fn_scale_breakdown']})")
    for cname in names:
        c = merged["per_class"][cname]
        print(
            f"  {cname:10s}: GT={c['gt_cardinality']:4d} TP={c['tp']:4d} FP={c['fp']:4d} FN={c['fn']:4d} "
            f"P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1_score']:.3f} AP@50={c['ap50']}"
        )
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
