from __future__ import annotations

import argparse
import csv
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

from uav_vod.metrics.detection import VideoEvaluationAccumulator, box_iou_matrix, evaluate_frame
from uav_vod.utils.visualize import render_diagnostic_frame


CLASS_MAPS: Dict[str, Dict[int, int]] = {
    "custom": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
    "visdrone": {0: 0, 1: 0, 2: 3, 3: 5, 5: 4, 9: 2},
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
    parser.add_argument("--save-vis", action="store_true", help="Export GT-vs-Pred overlay diagnostic images and per_frame.csv")
    parser.add_argument("--vis-limit", type=int, default=0, help="Limit exported overlay images (0 = all frames)")
    parser.add_argument("--model-label", type=str, default=None, help="Optional label shown on overlay HUD")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _compute_tp_pixel_errors(
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_statuses: List[str],
) -> tuple[List[float], List[float], Dict[int, List[float]], Dict[int, List[float]]]:
    center_errs: List[float] = []
    corner_maes: List[float] = []
    per_cls_center: Dict[int, List[float]] = {}
    per_cls_corner: Dict[int, List[float]] = {}
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return center_errs, corner_maes, per_cls_center, per_cls_corner

    iou_mat = box_iou_matrix(pred_boxes, gt_boxes)
    used_gt = set()
    for i, st in enumerate(pred_statuses):
        if st != "tp":
            continue
        cid = int(pred_classes[i])
        best_g = -1
        best_iou = -1.0
        for g in range(len(gt_boxes)):
            if g in used_gt or int(gt_classes[g]) != cid:
                continue
            v = float(iou_mat[i, g])
            if v > best_iou:
                best_iou = v
                best_g = g
        if best_g < 0:
            continue
        used_gt.add(best_g)
        pb = pred_boxes[i]
        gb = gt_boxes[best_g]
        pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
        gcx, gcy = 0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])
        c_err = float(np.hypot(pcx - gcx, pcy - gcy))
        b_mae = float(np.mean(np.abs(pb - gb)))
        center_errs.append(c_err)
        corner_maes.append(b_mae)
        per_cls_center.setdefault(cid, []).append(c_err)
        per_cls_corner.setdefault(cid, []).append(b_mae)
    return center_errs, corner_maes, per_cls_center, per_cls_corner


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

    first_img = cv2.imread(str(img_paths[0]))
    _ = model.predict(first_img, imgsz=args.imgsz, conf=args.map_conf, iou=args.nms_iou, max_det=args.max_det, device=device, half=use_half, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    acc_op = VideoEvaluationAccumulator(names, iou_threshold=args.eval_iou)
    acc_map = VideoEvaluationAccumulator(names, iou_threshold=args.eval_iou)
    det_times_ms: List[float] = []
    all_center_errs: List[float] = []
    all_corner_maes: List[float] = []
    per_cls_center_all: Dict[int, List[float]] = {i: [] for i in range(len(names))}
    per_cls_corner_all: Dict[int, List[float]] = {i: [] for i in range(len(names))}
    per_frame_rows: List[Dict[str, object]] = []

    vis_dir: Optional[Path] = None
    if args.save_vis:
        vis_dir = args.output_dir / "gt_vs_pred"
        vis_dir.mkdir(parents=True, exist_ok=True)
    hud_label = args.model_label or f"{args.weights.parent.parent.name} (conf>={args.conf:.2f})"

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

        r_map = evaluate_frame(
            frame_idx, pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes,
            ignored_regions=ign_boxes, iou_threshold=args.eval_iou,
        )
        acc_map.add_frame(r_map, pred_classes, pred_scores, gt_boxes, gt_classes)

        op_mask = pred_scores >= args.conf
        pb_op = pred_boxes[op_mask]
        pc_op = pred_classes[op_mask]
        ps_op = pred_scores[op_mask]
        r_op = evaluate_frame(
            frame_idx, pb_op, pc_op, ps_op, gt_boxes, gt_classes,
            ignored_regions=ign_boxes, iou_threshold=args.eval_iou,
        )
        acc_op.add_frame(r_op, pc_op, ps_op, gt_boxes, gt_classes)

        c_errs, b_maes, pcc, pcb = _compute_tp_pixel_errors(pb_op, pc_op, gt_boxes, gt_classes, r_op.pred_statuses)
        all_center_errs.extend(c_errs)
        all_corner_maes.extend(b_maes)
        for cid, vals in pcc.items():
            per_cls_center_all[cid].extend(vals)
        for cid, vals in pcb.items():
            per_cls_corner_all[cid].extend(vals)

        frame_fps = 1000.0 / max(det_times_ms[-1], 1e-6)
        per_frame_rows.append(
            {
                "frame_idx": frame_idx,
                "split": img_path.parent.parent.name,
                "image": img_path.name,
                "gt": r_op.gt_cardinality,
                "pred": r_op.pred_cardinality,
                "abs_count_err": r_op.cardinality_error,
                "tp": r_op.tp,
                "fp": r_op.fp,
                "fp_bg": r_op.fp_background,
                "fp_loc": r_op.fp_localization,
                "fp_cls": r_op.fp_class_confusion,
                "fp_dup": r_op.fp_duplicate,
                "fn": r_op.fn,
                "fn_small": r_op.fn_small,
                "precision": round(r_op.precision, 4),
                "recall": round(r_op.recall, 4),
                "f1": round(r_op.f1_score, 4),
                "mean_iou_tp": round(r_op.mean_iou, 4),
                "mean_center_shift_px": round(float(np.mean(c_errs)), 2) if c_errs else 0.0,
                "mean_bbox_mae_px": round(float(np.mean(b_maes)), 2) if b_maes else 0.0,
                "det_ms": round(det_times_ms[-1], 2),
            }
        )

        if vis_dir is not None and (args.vis_limit <= 0 or frame_idx <= args.vis_limit):
            vis_img = render_diagnostic_frame(
                frame_bgr=img,
                gt_boxes=gt_boxes,
                gt_classes=gt_classes,
                pred_boxes=pb_op,
                pred_classes=pc_op,
                pred_scores=ps_op,
                eval_res=r_op,
                class_names=names,
                model_label=hud_label,
                fps_det=frame_fps,
                pad_top=True,
            )
            out_name = f"{frame_idx:03d}_{img_path.parent.parent.name}_{img_path.stem}_gt_vs_pred.jpg"
            cv2.imwrite(str(vis_dir / out_name), vis_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    sum_op = acc_op.summarize()
    sum_map = acc_map.summarize()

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
    merged["tp_localization_deviation_px"] = {
        "mean_center_shift_px": round(float(np.mean(all_center_errs)), 2) if all_center_errs else 0.0,
        "median_center_shift_px": round(float(np.median(all_center_errs)), 2) if all_center_errs else 0.0,
        "p90_center_shift_px": round(float(np.percentile(all_center_errs, 90)), 2) if all_center_errs else 0.0,
        "mean_bbox_corner_mae_px": round(float(np.mean(all_corner_maes)), 2) if all_corner_maes else 0.0,
        "median_bbox_corner_mae_px": round(float(np.median(all_corner_maes)), 2) if all_corner_maes else 0.0,
    }
    for cid, cname in enumerate(names):
        merged["per_class"][cname]["ap50_at_operating_conf"] = merged["per_class"][cname]["ap50"]
        merged["per_class"][cname]["ap50"] = sum_map["per_class"][cname]["ap50"]
        c_vals = per_cls_center_all[cid]
        b_vals = per_cls_corner_all[cid]
        merged["per_class"][cname]["mean_center_shift_px"] = round(float(np.mean(c_vals)), 2) if c_vals else None
        merged["per_class"][cname]["mean_bbox_corner_mae_px"] = round(float(np.mean(b_vals)), 2) if b_vals else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "summary.json"
    out_json.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    out_csv = args.output_dir / "per_frame.csv"
    if per_frame_rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_frame_rows)

    print(f"=== Eval Summary: {args.weights.name} ({args.class_map}) on {len(img_paths)} images ===")
    print(
        f"mAP@50={merged['map50']:.4f} | P={merged['precision']:.4f} R={merged['recall']:.4f} "
        f"F1={merged['f1_score']:.4f} | MeanIoU={merged['mean_iou_tp']:.4f} | "
        f"CenterShift={merged['tp_localization_deviation_px']['mean_center_shift_px']:.2f}px "
        f"(med {merged['tp_localization_deviation_px']['median_center_shift_px']:.2f}px) | "
        f"BBoxMAE={merged['tp_localization_deviation_px']['mean_bbox_corner_mae_px']:.2f}px | "
        f"SmallRec={merged['small_object_recall']:.4f} | FPS_det={merged['fps_det']}"
    )
    print(f"TP={merged['tp']} FP={merged['fp']} ({merged['fp_breakdown']}) FN={merged['fn']} ({merged['fn_scale_breakdown']})")
    for cname in names:
        c = merged["per_class"][cname]
        cs = "-" if c["mean_center_shift_px"] is None else f"{c['mean_center_shift_px']:5.2f}px"
        bm = "-" if c["mean_bbox_corner_mae_px"] is None else f"{c['mean_bbox_corner_mae_px']:5.2f}px"
        print(
            f"  {cname:10s}: GT={c['gt_cardinality']:4d} TP={c['tp']:4d} FP={c['fp']:4d} FN={c['fn']:4d} "
            f"P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1_score']:.3f} AP@50={c['ap50']} "
            f"| dCenter={cs} dBox={bm}"
        )
    print(f"Saved: {out_json} & {out_csv}")
    if vis_dir is not None:
        print(f"Saved GT-vs-Pred overlay images -> {vis_dir}")


if __name__ == "__main__":
    main()
