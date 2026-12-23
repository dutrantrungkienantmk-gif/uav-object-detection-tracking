"""Run a pretrained YOLO11 model on a VisDrone-VID sequence with full GT diagnostics.

All artifacts for a run are grouped inside `outputs/<run_tag>/`:
1. `preds.json`      — Raw predictions JSON (down to `--map-conf`)
2. `per_frame.csv`   — Per-frame metrics table
3. `summary.json`    — Full sequence summary JSON
4. `demo.mp4`        — Annotated GT vs. YOLO comparison video (when `--save-video`)
5. `error_cases/`    — Top worst error frames (FN / FP / Cardinality)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from uav_vod.datasets.visdrone_vid import (
    VISDRONE_CLASSES,
    empty_frame_gt,
    list_sequence_frames,
    load_visdrone_vid_annotations,
)
from uav_vod.metrics.detection import VideoEvaluationAccumulator, evaluate_frame
from uav_vod.utils.visualize import render_diagnostic_frame


def create_video_writer(path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, int, int]:
    """Open an H.264 (avc1) VideoWriter compatible with VS Code/browsers/PowerPoint, with fallback."""
    out_w = width - (width % 2)
    out_h = height - (height % 2)
    candidates: List[tuple[int, str]] = []
    if sys.platform == "win32":
        candidates.append((cv2.CAP_MSMF, "avc1"))
    candidates.extend([(cv2.CAP_ANY, "avc1"), (cv2.CAP_ANY, "mp4v")])

    for backend, codec in candidates:
        writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*codec), fps, (out_w, out_h))
        if writer.isOpened():
            return writer, out_w, out_h
        writer.release()
    raise RuntimeError(f"Could not initialize VideoWriter for {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 diagnostic on VisDrone-VID.")
    parser.add_argument(
        "--model-key",
        type=str,
        default="yolo11m_visdrone",
        help="Model key inside configs/models.yaml",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/models.yaml"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs"),
        help="Parent directory where `<run_tag>/` artifacts are saved",
    )
    parser.add_argument(
        "--sequence-dir",
        type=Path,
        default=Path("data/raw/visdrone_vid/VisDrone2019-VID-val/sequences/uav0000268_05773_v"),
    )
    parser.add_argument(
        "--annotation-file",
        type=Path,
        default=Path("data/raw/visdrone_vid/VisDrone2019-VID-val/annotations/uav0000268_05773_v.txt"),
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference imgsz")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Operating confidence threshold: used for P/R/F1, cardinality, error analysis and the demo video",
    )
    parser.add_argument(
        "--map-conf",
        type=float,
        default=0.001,
        help="Inference confidence threshold for AP/mAP (standard COCO/VisDrone protocol keeps ~all detections)",
    )
    parser.add_argument("--nms-iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument(
        "--max-det",
        type=int,
        default=500,
        help="Max detections per image (VisDrone standard = 500; Ultralytics default would be 300)",
    )
    parser.add_argument("--eval-iou", type=float, default=0.50, help="Evaluation IoU threshold")
    parser.add_argument("--fps", type=int, default=30, help="Output demo video FPS")
    parser.add_argument("--save-video", action="store_true", help="Render GT vs YOLO demo .mp4")
    parser.add_argument("--save-error-frames", type=int, default=5, help="Save top-K worst frames")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    if args.model_key not in cfg["models"]:
        raise KeyError(f"Unknown model key '{args.model_key}'. Available: {list(cfg['models'].keys())}")

    mcfg = cfg["models"][args.model_key]
    weights_path = Path(mcfg["weights"])
    imgsz = args.imgsz if args.imgsz is not None else int(mcfg.get("imgsz", 640))
    ignore_class_ids = mcfg.get("ignore_class_ids", [])
    device = 0 if torch.cuda.is_available() else "cpu"

    seq_name = args.sequence_dir.name
    run_tag = f"{args.model_key}_img{imgsz}_{seq_name}"

    gt_map = load_visdrone_vid_annotations(args.annotation_file)
    frames = list_sequence_frames(args.sequence_dir)
    if not frames:
        raise RuntimeError(f"No .jpg frames found in {args.sequence_dir}")

    first_img = cv2.imread(str(frames[0][1]))
    if first_img is None:
        raise RuntimeError(f"Could not read image: {frames[0][1]}")
    height, width = first_img.shape[:2]

    # Predict once at the low mAP threshold; operating-point metrics re-filter these detections at --conf.
    infer_conf = min(args.map_conf, args.conf)

    model = YOLO(str(weights_path))
    # Warmup GPU
    _ = model.predict(
        first_img, imgsz=imgsz, conf=infer_conf, iou=args.nms_iou, max_det=args.max_det, device=device, verbose=False
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    run_dir = args.output_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    video_writer = None
    out_w, out_h = width, height
    demo_video_path = run_dir / "demo.mp4"
    if args.save_video:
        video_writer, out_w, out_h = create_video_writer(demo_video_path, float(args.fps), width, height)

    accumulator = VideoEvaluationAccumulator(VISDRONE_CLASSES, iou_threshold=args.eval_iou)  # operating point
    ap_accumulator = VideoEvaluationAccumulator(VISDRONE_CLASSES, iou_threshold=args.eval_iou)  # AP / mAP
    per_frame_rows: List[dict] = []
    raw_predictions: List[dict] = []
    det_times_ms: List[float] = []
    e2e_times_ms: List[float] = []

    # Keep lightweight records to extract top worst error frames after sequence completes
    frame_records = []

    for fid, img_path in frames:
        t_e2e_start = time.perf_counter()
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_det_start = time.perf_counter()
        results = model.predict(
            img_bgr,
            imgsz=imgsz,
            conf=infer_conf,
            iou=args.nms_iou,
            max_det=args.max_det,
            device=device,
            verbose=False,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        det_ms = (time.perf_counter() - t_det_start) * 1000.0
        det_times_ms.append(det_ms)

        boxes_obj = results[0].boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            all_boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
            all_classes = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
            all_scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
        else:
            all_boxes = np.zeros((0, 4), dtype=np.float32)
            all_classes = np.zeros((0,), dtype=np.int64)
            all_scores = np.zeros((0,), dtype=np.float32)

        gt = gt_map.get(fid, empty_frame_gt(fid))

        # (1) AP / mAP: every detection down to --map-conf
        ap_res = evaluate_frame(
            frame_id=fid,
            pred_boxes=all_boxes,
            pred_classes=all_classes,
            pred_scores=all_scores,
            gt_boxes=gt.boxes,
            gt_classes=gt.classes,
            ignored_regions=gt.ignored_regions,
            iou_threshold=args.eval_iou,
            ignore_class_ids=ignore_class_ids,
        )
        ap_accumulator.add_frame(ap_res, all_classes, all_scores, gt.boxes, gt.classes)

        # (2) Operating point: only detections with score >= --conf
        keep = all_scores >= args.conf
        pred_boxes, pred_classes, pred_scores = all_boxes[keep], all_classes[keep], all_scores[keep]
        eval_res = evaluate_frame(
            frame_id=fid,
            pred_boxes=pred_boxes,
            pred_classes=pred_classes,
            pred_scores=pred_scores,
            gt_boxes=gt.boxes,
            gt_classes=gt.classes,
            ignored_regions=gt.ignored_regions,
            iou_threshold=args.eval_iou,
            ignore_class_ids=ignore_class_ids,
        )
        accumulator.add_frame(eval_res, pred_classes, pred_scores, gt.boxes, gt.classes)

        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        e2e_times_ms.append(e2e_ms)
        inst_fps = 1000.0 / max(det_ms, 1e-3)

        if video_writer is not None:
            vis_frame = render_diagnostic_frame(
                frame_bgr=img_bgr,
                gt_boxes=gt.boxes,
                gt_classes=gt.classes,
                pred_boxes=pred_boxes,
                pred_classes=pred_classes,
                pred_scores=pred_scores,
                eval_res=eval_res,
                class_names=VISDRONE_CLASSES,
                model_label=f"{args.model_key} ({imgsz}px)",
                fps_det=inst_fps,
            )
            if vis_frame.shape[1] != out_w or vis_frame.shape[0] != out_h:
                vis_frame = vis_frame[:out_h, :out_w]
            video_writer.write(vis_frame)

        raw_predictions.append(
            {
                "frame_id": fid,
                # All detections down to --map-conf, so any threshold can be re-evaluated offline
                "boxes_xyxy": np.round(all_boxes, 2).tolist(),
                "classes": all_classes.tolist(),
                "scores": np.round(all_scores, 4).tolist(),
            }
        )

        per_frame_rows.append(
            {
                "frame_id": fid,
                "gt_object_cardinality": eval_res.gt_cardinality,
                "pred_cardinality": eval_res.pred_cardinality,
                "cardinality_error": eval_res.cardinality_error,
                "tp": eval_res.tp,
                "fp": eval_res.fp,
                "fn": eval_res.fn,
                "ignored_preds": eval_res.ignored_preds,
                "mean_iou": round(eval_res.mean_iou, 4),
                "precision": round(eval_res.precision, 4),
                "recall": round(eval_res.recall, 4),
                "f1_score": round(eval_res.f1_score, 4),
                "fp_bg": eval_res.fp_background,
                "fp_loc": eval_res.fp_localization,
                "fp_cls": eval_res.fp_class_confusion,
                "fp_dup": eval_res.fp_duplicate,
                "fn_small": eval_res.fn_small,
                "fn_medium": eval_res.fn_medium,
                "fn_large": eval_res.fn_large,
                "det_ms": round(det_ms, 2),
            }
        )
        frame_records.append((fid, img_path, gt, pred_boxes, pred_classes, pred_scores, eval_res, inst_fps))

    if video_writer is not None:
        video_writer.release()

    # Export predictions JSON
    pred_out = run_dir / "preds.json"
    pred_out.write_text(json.dumps(raw_predictions), encoding="utf-8")

    # Export per-frame CSV
    csv_out = run_dir / "per_frame.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_frame_rows)

    # Save top worst frames for error analysis
    saved_error_imgs: List[str] = []
    if args.save_error_frames > 0:
        err_dir = run_dir / "error_cases"
        err_dir.mkdir(parents=True, exist_ok=True)
        ranked = sorted(
            frame_records,
            key=lambda item: (item[6].fp + item[6].fn, item[6].cardinality_error),
            reverse=True,
        )[: args.save_error_frames]
        for rank_idx, (fid, img_path, gt, p_boxes, p_cls, p_sc, ev, fps_val) in enumerate(ranked, 1):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            vis = render_diagnostic_frame(
                img_bgr, gt.boxes, gt.classes, p_boxes, p_cls, p_sc, ev, VISDRONE_CLASSES, f"{args.model_key} ({imgsz}px)", fps_val
            )
            out_img = err_dir / f"rank{rank_idx}_frame{fid:04d}_FP{ev.fp}_FN{ev.fn}.jpg"
            cv2.imwrite(str(out_img), vis)
            saved_error_imgs.append(str(out_img))

    # Build and export overall summary JSON
    summary = accumulator.summarize()
    ap_summary = ap_accumulator.summarize()
    # AP fields come from the low-threshold run (standard protocol); everything else is at the operating --conf.
    summary["map50_at_operating_conf"] = summary["map50"]  # truncated PR curve, kept only for comparison
    summary["map50"] = ap_summary["map50"]
    for cname, stats in summary["per_class"].items():
        stats["ap50"] = ap_summary["per_class"][cname]["ap50"]
    avg_det_ms = float(np.mean(det_times_ms))
    avg_e2e_ms = float(np.mean(e2e_times_ms))
    summary["run_tag"] = run_tag
    summary["model_key"] = args.model_key
    summary["weights"] = str(weights_path)
    summary["sequence"] = seq_name
    summary["resolution"] = f"{width}x{height}"
    summary["imgsz"] = imgsz
    summary["conf_threshold"] = args.conf
    summary["map_conf_threshold"] = infer_conf
    summary["nms_iou"] = args.nms_iou
    summary["max_det"] = args.max_det
    summary["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary["avg_det_ms"] = round(avg_det_ms, 2)
    summary["fps_det"] = round(1000.0 / max(avg_det_ms, 1e-3), 1)
    summary["avg_e2e_ms"] = round(avg_e2e_ms, 2)
    summary["fps_e2e"] = round(1000.0 / max(avg_e2e_ms, 1e-3), 1)
    summary["artifacts"] = {
        "predictions_json": str(pred_out),
        "per_frame_csv": str(csv_out),
        "demo_video": str(demo_video_path) if args.save_video else None,
        "error_case_images": saved_error_imgs,
    }

    summary_out = run_dir / "summary.json"
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary
    print(f"\n=== DIAGNOSTIC SUMMARY: {run_tag} ({width}x{height}, device={summary['device']}) ===")
    print(
        f"Frames: {summary['num_frames']} | GT Card Total: {summary['gt_object_cardinality_total']} "
        f"(avg {summary['gt_object_cardinality_avg_per_frame']}/fr) | "
        f"Pred Card: {summary['pred_cardinality_total']} | Card MAE: {summary['cardinality_mae_per_frame']}/fr"
    )
    print(
        f"TP: {summary['tp']} | FP: {summary['fp']} | FN: {summary['fn']} | "
        f"Ignored: {summary['ignored_predictions']}"
    )
    print(
        f"Mean IoU(TP): {summary['mean_iou_tp']:.4f} | Precision: {summary['precision']:.4f} | "
        f"Recall: {summary['recall']:.4f} | F1(FS): {summary['f1_score']:.4f}  (at conf>={args.conf})"
    )
    print(
        f"mAP@50: {summary['map50']:.4f} (conf>={infer_conf}, max_det={args.max_det}) | "
        f"truncated mAP@50 at conf>={args.conf}: {summary['map50_at_operating_conf']:.4f}"
    )
    print(
        f"Small-Object (<32x32) Recall: {summary['small_object_recall']:.4f} "
        f"({summary['small_object_tp_total']}/{summary['small_object_gt_total']})"
    )
    print(f"FP Breakdown: {summary['fp_breakdown']}")
    print(f"FN Scale Breakdown: {summary['fn_scale_breakdown']}")
    print(f"Top Class Confusions: {summary['top_class_confusions'][:5]}")
    print(f"Speed: FPS_det={summary['fps_det']} ({summary['avg_det_ms']} ms) | FPS_e2e={summary['fps_e2e']} ({summary['avg_e2e_ms']} ms)")
    print(f"Saved summary -> {summary_out}")


if __name__ == "__main__":
    main()
