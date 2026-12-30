from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO


CLASS_PALETTE = [
    (60, 220, 60),
    (80, 200, 140),
    (255, 200, 0),
    (255, 130, 40),
    (230, 100, 200),
    (40, 140, 255),
    (0, 215, 255),
    (180, 180, 255),
    (60, 60, 255),
    (255, 60, 180),
    (160, 160, 160),
]


def create_video_writer(path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, int, int]:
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


def _color_for_class(cls_id: int) -> tuple[int, int, int]:
    return CLASS_PALETTE[cls_id % len(CLASS_PALETTE)]


def _draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y_top: int,
    bg_color: tuple[int, int, int],
    font_scale: float = 0.42,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    h, w = img.shape[:2]
    px = max(0, min(x, w - tw - 4))
    py = max(th + 4, min(y_top, h - baseline - 2))
    cv2.rectangle(img, (px, py - th - 3), (min(w, px + tw + 4), min(h, py + baseline)), bg_color, -1)
    lum = 0.114 * bg_color[0] + 0.587 * bg_color[1] + 0.299 * bg_color[2]
    txt_col = (15, 15, 15) if lum > 145 else (255, 255, 255)
    cv2.putText(img, text, (px + 2, py - 1), font, font_scale, txt_col, 1, cv2.LINE_AA)


def render_inference_frame(
    frame_bgr: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    scores: np.ndarray,
    track_ids: np.ndarray | None,
    names: Dict[int, str],
    model_label: str,
    frame_idx: int,
    total_frames: int,
    timestamp_s: float,
    fps_det: float,
) -> np.ndarray:
    img = frame_bgr.copy()
    cls_counts = Counter(int(c) for c in classes)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cid = int(classes[i])
        score = float(scores[i])
        color = _color_for_class(cid)
        cname = names.get(cid, str(cid))
        area = max(0, x2 - x1) * max(0, y2 - y1)
        thick = 2 if area >= 1600 else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        if track_ids is not None and i < len(track_ids) and track_ids[i] >= 0:
            tag = f"#{int(track_ids[i])} {cname} {score:.2f}"
        else:
            tag = f"{cname} {score:.2f}"
        _draw_label(img, tag, x1, y1 - 2, color, font_scale=0.38)

    h, w = img.shape[:2]
    hud_h = 54
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (18, 18, 24), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)

    line1 = (
        f"{model_label} | Frame {frame_idx}/{total_frames} (t={timestamp_s:6.2f}s) | "
        f"Detections: {len(boxes)} | Det FPS: {fps_det:.1f}"
    )
    top_classes = "  ".join(f"{names.get(c, c)}:{cnt}" for c, cnt in cls_counts.most_common(8))
    line2 = f"Classes: {top_classes}" if top_classes else "Classes: (none)"

    cv2.putText(img, line1, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(img, line2, (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1, cv2.LINE_AA)
    return img


def segment_for_time(t_s: float) -> str:
    if t_s <= 132.0:
        return "train_0_132s"
    if t_s < 135.0:
        return "buffer_132_135s"
    if t_s <= 152.0:
        return "val_135_152s"
    if t_s < 155.0:
        return "buffer_152_155s"
    return "test_155_end"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pretrained or fine-tuned YOLO11 inference on a custom video.")
    parser.add_argument("--video", type=Path, default=Path("data/raw/custom_videos/train/visdrone_custom.mp4"))
    parser.add_argument("--model-key", type=str, default="yolo11m_visdrone")
    parser.add_argument("--weights", type=Path, default=None, help="Optional direct path to a custom trained .pt file")
    parser.add_argument("--run-label", type=str, default=None, help="Custom model tag for HUD and output folder name")
    parser.add_argument("--dataset-trained", type=str, default="visdrone_custom", help="Dataset label for summary.json when using --weights")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional exact output folder (e.g. outputs/train/v1_demo)")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference imgsz from models.yaml")
    parser.add_argument("--conf", type=float, default=None, help="Override conf threshold")
    parser.add_argument("--nms-iou", type=float, default=None, help="Override NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=500, help="Max detections per frame")
    parser.add_argument("--half", action="store_true", help="Use FP16 half precision on CUDA")
    parser.add_argument("--tracker", type=str, default=None, help="Optional Ultralytics tracker yaml (e.g. botsort.yaml)")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames processed (0 = full video)")
    parser.add_argument("--save-video", action="store_true", help="Write annotated demo mp4")
    parser.add_argument("--video-name", type=str, default=None, help="Output video filename (e.g. train_v2_demo.mp4)")
    parser.add_argument("--sample-interval-sec", type=float, default=20.0, help="Save annotated JPG every N seconds")
    parser.add_argument("--keep-ignored", action="store_true", help="Keep ignore_class_ids (e.g. 'others') in output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.weights is not None:
        weights_path = args.weights
        model_key = args.run_label or (
            weights_path.parent.parent.name if weights_path.parent.name == "weights" else weights_path.stem
        )
        mcfg = {
            "dataset_trained": args.dataset_trained,
            "params_m": None,
            "imgsz": 1280,
            "conf_threshold": 0.25,
            "iou_threshold": 0.45,
            "ignore_class_ids": [],
        }
    else:
        cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
        if args.model_key not in cfg["models"]:
            raise KeyError(f"Unknown model key '{args.model_key}'. Available: {list(cfg['models'].keys())}")
        mcfg = cfg["models"][args.model_key]
        weights_path = Path(mcfg["weights"])
        model_key = args.run_label or args.model_key

    imgsz = args.imgsz if args.imgsz is not None else int(mcfg.get("imgsz", 640))
    conf = args.conf if args.conf is not None else float(mcfg.get("conf_threshold", 0.25))
    nms_iou = args.nms_iou if args.nms_iou is not None else float(mcfg.get("iou_threshold", 0.45))
    ignore_ids = set() if args.keep_ignored else set(mcfg.get("ignore_class_ids", []))
    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = bool(args.half and torch.cuda.is_available())

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(total_video_frames, args.max_frames) if args.max_frames > 0 else total_video_frames

    mode_tag = f"trk_{Path(args.tracker).stem}" if args.tracker else "det"
    if args.output_dir is not None:
        run_dir = args.output_dir
        run_tag = run_dir.name
    else:
        run_tag = f"{model_key}_{mode_tag}_img{imgsz}_{args.video.stem}"
        run_dir = args.output_root / run_tag
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    names: Dict[int, str] = {int(k): str(v) for k, v in model.names.items()}
    if mcfg.get("params_m") is None:
        mcfg["params_m"] = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)

    dummy = np.zeros((height, width, 3), dtype=np.uint8)
    _ = model.predict(dummy, imgsz=imgsz, conf=conf, iou=nms_iou, max_det=args.max_det, device=device, half=use_half, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    video_writer = None
    out_w, out_h = width, height
    video_filename = args.video_name or (f"{model_key}_demo.mp4" if args.weights is not None else "demo.mp4")
    if not video_filename.lower().endswith(".mp4"):
        video_filename += ".mp4"
    demo_path = run_dir / video_filename
    if args.save_video:
        video_writer, out_w, out_h = create_video_writer(demo_path, fps_video, width, height)

    sample_step = max(1, int(round(args.sample_interval_sec * fps_video)))
    sample_frame_indices = set(range(1, target_frames + 1, sample_step))
    for ts in [10, 30, 60, 90, 120, 140, 165, 180]:
        f_idx = int(round(ts * fps_video)) + 1
        if 1 <= f_idx <= target_frames:
            sample_frame_indices.add(f_idx)

    per_frame_rows: List[dict] = []
    det_times_ms: List[float] = []
    e2e_times_ms: List[float] = []

    class_counts = Counter()
    class_conf_sum: Dict[int, float] = defaultdict(float)
    ignored_count = 0
    scale_counts = {"small_lt32": 0, "medium_32_96": 0, "large_ge96": 0}
    segment_stats: Dict[str, dict] = defaultdict(lambda: {"frames": 0, "detections": 0, "classes": Counter()})
    saved_samples: List[str] = []
    unique_tracks: set[int] = set()

    max_det_frame = {"frame_id": 0, "timestamp_s": 0.0, "count": -1}
    min_det_frame = {"frame_id": 0, "timestamp_s": 0.0, "count": 10**9}
    peak_frame_img = None

    model_label = f"{model_key} ({imgsz}px, conf>={conf:.2f})"
    t_wall_start = time.perf_counter()

    frame_idx = 0
    while frame_idx < target_frames:
        t_e2e_start = time.perf_counter()
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        timestamp_s = (frame_idx - 1) / fps_video

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_det_start = time.perf_counter()
        if args.tracker:
            results = model.track(
                frame_bgr,
                imgsz=imgsz,
                conf=conf,
                iou=nms_iou,
                max_det=args.max_det,
                device=device,
                half=use_half,
                tracker=args.tracker,
                persist=True,
                verbose=False,
            )
        else:
            results = model.predict(
                frame_bgr,
                imgsz=imgsz,
                conf=conf,
                iou=nms_iou,
                max_det=args.max_det,
                device=device,
                half=use_half,
                verbose=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        det_ms = (time.perf_counter() - t_det_start) * 1000.0
        det_times_ms.append(det_ms)

        boxes_obj = results[0].boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            raw_boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
            raw_classes = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
            raw_scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
            raw_ids = (
                boxes_obj.id.detach().cpu().numpy().astype(np.int64)
                if boxes_obj.id is not None
                else None
            )
        else:
            raw_boxes = np.zeros((0, 4), dtype=np.float32)
            raw_classes = np.zeros((0,), dtype=np.int64)
            raw_scores = np.zeros((0,), dtype=np.float32)
            raw_ids = None

        if ignore_ids and len(raw_classes) > 0:
            keep_mask = np.array([int(c) not in ignore_ids for c in raw_classes], dtype=bool)
            ignored_count += int(np.sum(~keep_mask))
            boxes = raw_boxes[keep_mask]
            classes = raw_classes[keep_mask]
            scores = raw_scores[keep_mask]
            track_ids = raw_ids[keep_mask] if raw_ids is not None else None
        else:
            boxes, classes, scores, track_ids = raw_boxes, raw_classes, raw_scores, raw_ids

        n_det = len(boxes)
        f_small = f_med = f_large = 0
        seg = segment_for_time(timestamp_s)
        segment_stats[seg]["frames"] += 1
        segment_stats[seg]["detections"] += n_det

        for i in range(n_det):
            cid = int(classes[i])
            sc = float(scores[i])
            class_counts[cid] += 1
            class_conf_sum[cid] += sc
            segment_stats[seg]["classes"][names.get(cid, str(cid))] += 1
            area = max(0.0, float(boxes[i, 2] - boxes[i, 0])) * max(0.0, float(boxes[i, 3] - boxes[i, 1]))
            if area < 1024.0:
                f_small += 1
                scale_counts["small_lt32"] += 1
            elif area < 9216.0:
                f_med += 1
                scale_counts["medium_32_96"] += 1
            else:
                f_large += 1
                scale_counts["large_ge96"] += 1
            if track_ids is not None and track_ids[i] >= 0:
                unique_tracks.add(int(track_ids[i]))

        inst_fps = 1000.0 / max(det_ms, 1e-3)
        need_render = (video_writer is not None) or (frame_idx in sample_frame_indices) or (n_det > max_det_frame["count"])
        vis_frame = None
        if need_render:
            vis_frame = render_inference_frame(
                frame_bgr=frame_bgr,
                boxes=boxes,
                classes=classes,
                scores=scores,
                track_ids=track_ids,
                names=names,
                model_label=model_label,
                frame_idx=frame_idx,
                total_frames=target_frames,
                timestamp_s=timestamp_s,
                fps_det=inst_fps,
            )

        if video_writer is not None and vis_frame is not None:
            out_frame = vis_frame[:out_h, :out_w] if (vis_frame.shape[1] != out_w or vis_frame.shape[0] != out_h) else vis_frame
            video_writer.write(out_frame)

        if frame_idx in sample_frame_indices and vis_frame is not None:
            sample_path = samples_dir / f"sample_f{frame_idx:04d}_t{int(round(timestamp_s)):03d}s_n{n_det}.jpg"
            cv2.imwrite(str(sample_path), vis_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved_samples.append(str(sample_path))

        if n_det > max_det_frame["count"]:
            max_det_frame = {"frame_id": frame_idx, "timestamp_s": round(timestamp_s, 2), "count": n_det}
            peak_frame_img = vis_frame
        if n_det < min_det_frame["count"]:
            min_det_frame = {"frame_id": frame_idx, "timestamp_s": round(timestamp_s, 2), "count": n_det}

        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        e2e_times_ms.append(e2e_ms)

        f_cls = Counter(int(c) for c in classes)
        per_frame_rows.append(
            {
                "frame_id": frame_idx,
                "timestamp_s": round(timestamp_s, 3),
                "segment": seg,
                "num_detections": n_det,
                "avg_conf": round(float(np.mean(scores)), 4) if n_det > 0 else 0.0,
                "small_lt32": f_small,
                "medium_32_96": f_med,
                "large_ge96": f_large,
                "det_ms": round(det_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
                "top_classes": ";".join(f"{names.get(c, c)}:{cnt}" for c, cnt in f_cls.most_common()),
            }
        )

        if frame_idx % 500 == 0 or frame_idx == target_frames:
            elapsed = time.perf_counter() - t_wall_start
            avg_d = float(np.mean(det_times_ms))
            print(
                f"[{frame_idx:4d}/{target_frames}] t={timestamp_s:6.1f}s | det={n_det:3d} | "
                f"avg_det={avg_d:.1f}ms ({1000.0/max(avg_d,1e-3):.1f} FPS) | elapsed={elapsed:.1f}s",
                flush=True,
            )

    cap.release()
    if video_writer is not None:
        video_writer.release()

    if peak_frame_img is not None:
        peak_path = samples_dir / f"peak_f{max_det_frame['frame_id']:04d}_t{int(round(max_det_frame['timestamp_s'])):03d}s_n{max_det_frame['count']}.jpg"
        cv2.imwrite(str(peak_path), peak_frame_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved_samples.append(str(peak_path))

    csv_path = run_dir / "per_frame.csv"
    if per_frame_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_frame_rows)

    total_dets = int(sum(class_counts.values()))
    avg_det_ms = float(np.mean(det_times_ms)) if det_times_ms else 0.0
    avg_e2e_ms = float(np.mean(e2e_times_ms)) if e2e_times_ms else 0.0
    det_counts_arr = np.array([r["num_detections"] for r in per_frame_rows], dtype=np.float32)

    per_class_summary = {}
    for cid, cnt in class_counts.most_common():
        cname = names.get(cid, str(cid))
        per_class_summary[cname] = {
            "class_id": cid,
            "count": int(cnt),
            "share_pct": round(100.0 * cnt / max(total_dets, 1), 2),
            "avg_per_frame": round(cnt / max(frame_idx, 1), 2),
            "mean_conf": round(class_conf_sum[cid] / max(cnt, 1), 4),
        }

    seg_summary = {}
    for seg_name, st in segment_stats.items():
        n_fr = max(st["frames"], 1)
        seg_summary[seg_name] = {
            "frames": st["frames"],
            "total_detections": st["detections"],
            "avg_detections_per_frame": round(st["detections"] / n_fr, 2),
            "top_classes": dict(st["classes"].most_common(6)),
        }

    summary = {
        "run_tag": run_tag,
        "video": str(args.video),
        "resolution": f"{width}x{height}",
        "video_fps": fps_video,
        "frames_processed": frame_idx,
        "duration_s": round(frame_idx / fps_video, 2),
        "model_key": model_key,
        "weights": str(weights_path),
        "dataset_trained": mcfg.get("dataset_trained"),
        "params_m": mcfg.get("params_m"),
        "imgsz": imgsz,
        "conf_threshold": conf,
        "nms_iou": nms_iou,
        "max_det": args.max_det,
        "half_fp16": use_half,
        "tracker": args.tracker,
        "keep_ignored_classes": args.keep_ignored,
        "ignored_class_ids_filtered": sorted(ignore_ids),
        "ignored_detections_filtered": ignored_count,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_detections": total_dets,
        "avg_detections_per_frame": round(float(np.mean(det_counts_arr)), 2) if len(det_counts_arr) else 0.0,
        "median_detections_per_frame": round(float(np.median(det_counts_arr)), 2) if len(det_counts_arr) else 0.0,
        "p95_detections_per_frame": round(float(np.percentile(det_counts_arr, 95)), 2) if len(det_counts_arr) else 0.0,
        "max_det_frame": max_det_frame,
        "min_det_frame": min_det_frame,
        "frames_with_zero_detections": int(np.sum(det_counts_arr == 0)),
        "unique_track_ids": len(unique_tracks) if args.tracker else None,
        "scale_distribution": {
            k: {"count": v, "share_pct": round(100.0 * v / max(total_dets, 1), 2)}
            for k, v in scale_counts.items()
        },
        "per_class": per_class_summary,
        "segments": seg_summary,
        "avg_det_ms": round(avg_det_ms, 2),
        "fps_det": round(1000.0 / max(avg_det_ms, 1e-3), 1),
        "avg_e2e_ms": round(avg_e2e_ms, 2),
        "fps_e2e": round(1000.0 / max(avg_e2e_ms, 1e-3), 1),
        "wall_time_s": round(time.perf_counter() - t_wall_start, 2),
        "artifacts": {
            "demo_video": str(demo_path) if args.save_video else None,
            "per_frame_csv": str(csv_path),
            "samples_dir": str(samples_dir),
            "sample_images": saved_samples,
        },
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== TRIAL INFERENCE SUMMARY: {run_tag} ===")
    print(
        f"Frames: {frame_idx} ({summary['duration_s']}s) | Total Detections: {total_dets} "
        f"(avg {summary['avg_detections_per_frame']}/fr, max {max_det_frame['count']} @ f{max_det_frame['frame_id']})"
    )
    print(f"Scale: {summary['scale_distribution']}")
    print("Per-class detections:")
    for cname, st in per_class_summary.items():
        print(f"  - {cname:16s}: {st['count']:7d} ({st['share_pct']:5.2f}%) | avg {st['avg_per_frame']:5.2f}/fr | mean_conf={st['mean_conf']:.3f}")
    print(
        f"Speed: FPS_det={summary['fps_det']} ({summary['avg_det_ms']} ms) | "
        f"FPS_e2e={summary['fps_e2e']} ({summary['avg_e2e_ms']} ms) | Wall={summary['wall_time_s']}s"
    )
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
