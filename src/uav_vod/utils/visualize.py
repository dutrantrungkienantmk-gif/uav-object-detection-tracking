"""OpenCV visualization helpers for GT vs. Prediction diagnostic frames."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from uav_vod.metrics.detection import FrameEvalResult, box_iou_matrix

COLOR_GT_MATCHED = (60, 220, 60)     # Green: GT matched by model
COLOR_GT_MISSED = (0, 215, 255)      # Yellow: FN (missed GT)
COLOR_PRED_TP = (255, 190, 0)        # Cyan-Blue: TP prediction
COLOR_PRED_FP_BG = (40, 40, 255)     # Red: Background FP
COLOR_PRED_FP_LOC = (0, 120, 255)    # Orange: Localization FP
COLOR_PRED_FP_CLS = (255, 50, 220)   # Magenta: Class Confusion FP
COLOR_PRED_FP_DUP = (180, 0, 180)    # Purple: Duplicate FP
COLOR_IOU_FILL = (140, 240, 140)     # Soft green-cyan tint for GT ∩ Pred overlap

SHORT_NAMES = {
    "pedestrian": "ped",
    "people": "ppl",
    "bicycle": "bik",
    "car": "car",
    "van": "van",
    "truck": "trk",
    "tricycle": "tri",
    "awning-tricycle": "awn",
    "bus": "bus",
    "motor": "mot",
}


def _short_name(cls_id: int, class_names: Sequence[str]) -> str:
    raw = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
    return SHORT_NAMES.get(raw, raw)


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 5,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness)
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)


def _draw_tiny_label(
    img: np.ndarray,
    text: str,
    x: int,
    y_baseline: int,
    text_color: tuple[int, int, int],
    font_scale: float = 0.30,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    h, w = img.shape[:2]
    px = max(0, min(x, w - tw - 3))
    py = max(th + 2, min(y_baseline, h - baseline - 1))
    x0, y0 = px, py - th - 1
    x1, y1 = min(w, px + tw + 2), min(h, py + baseline)
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * 0.40).astype(np.uint8)
    cv2.putText(img, text, (px + 1, py), font, font_scale, text_color, 1, cv2.LINE_AA)


def render_diagnostic_frame(
    frame_bgr: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_scores: np.ndarray,
    eval_res: FrameEvalResult,
    class_names: Sequence[str],
    model_label: str,
    fps_det: float,
    pad_top: bool = False,
) -> np.ndarray:
    """Overlay GT boxes, YOLO predictions, shaded IoU overlap, compact labels, and HUD."""
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    # 1. Softly shade GT ∩ Pred intersection regions for TP / FP_LOC to visualize IoU
    if len(pred_boxes) > 0 and len(gt_boxes) > 0:
        iou_mat = box_iou_matrix(pred_boxes, gt_boxes)
        shade = img.copy()
        has_shade = False
        for i, pbox in enumerate(pred_boxes):
            status = eval_res.pred_statuses[i] if i < len(eval_res.pred_statuses) else "ignored"
            if status not in ("tp", "fp_loc"):
                continue
            g_idx = int(np.argmax(iou_mat[i]))
            if iou_mat[i, g_idx] <= 0.0:
                continue
            gbox = gt_boxes[g_idx]
            ix1 = max(0, int(round(max(pbox[0], gbox[0]))))
            iy1 = max(0, int(round(max(pbox[1], gbox[1]))))
            ix2 = min(w, int(round(min(pbox[2], gbox[2]))))
            iy2 = min(h, int(round(min(pbox[3], gbox[3]))))
            if ix2 > ix1 and iy2 > iy1:
                fill_col = COLOR_IOU_FILL if status == "tp" else COLOR_PRED_FP_LOC
                cv2.rectangle(shade, (ix1, iy1), (ix2, iy2), fill_col, -1)
                has_shade = True
        if has_shade:
            cv2.addWeighted(shade, 0.22, img, 0.78, 0.0, img)

    # 2. Draw GT boxes (solid green if matched, dashed yellow if missed FN)
    for i, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        sname = _short_name(int(gt_classes[i]), class_names)
        thick = 2 if (x2 - x1) * (y2 - y1) >= 2500 else 1
        if i < len(eval_res.gt_matched) and bool(eval_res.gt_matched[i]):
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_GT_MATCHED, thick)
        else:
            _draw_dashed_rect(img, (x1, y1), (x2, y2), COLOR_GT_MISSED, thickness=1, dash_len=5)
            _draw_tiny_label(img, f"FN:{sname}", x1, y1 - 2, COLOR_GT_MISSED)

    # 3. Draw predictions with compact labels and IoU
    status_color_map = {
        "tp": COLOR_PRED_TP,
        "fp_bg": COLOR_PRED_FP_BG,
        "fp_loc": COLOR_PRED_FP_LOC,
        "fp_cls": COLOR_PRED_FP_CLS,
        "fp_dup": COLOR_PRED_FP_DUP,
    }
    for i, box in enumerate(pred_boxes):
        status = eval_res.pred_statuses[i] if i < len(eval_res.pred_statuses) else "ignored"
        if status == "ignored":
            continue
        color = status_color_map.get(status, COLOR_PRED_FP_BG)
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        sname = _short_name(int(pred_classes[i]), class_names)
        score = float(pred_scores[i])
        iou_val = eval_res.pred_matched_ious[i] if i < len(eval_res.pred_matched_ious) else 0.0
        thick = 2 if (x2 - x1) * (y2 - y1) >= 2500 else 1

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        if status == "tp":
            tag = f"{sname} IoU:{iou_val:.2f}"
        elif status == "fp_loc":
            tag = f"LOC IoU:{iou_val:.2f}"
        elif status == "fp_cls":
            tag = f"CLS:{sname}"
        elif status == "fp_dup":
            tag = f"DUP:{sname}"
        else:
            tag = f"BG:{sname} {score:.2f}"
        _draw_tiny_label(img, tag, x1, y2 + 9, color)

    # 4. Compact HUD (placed in an external top strip when pad_top=True so it never covers objects)
    hud_h = 54
    if pad_top:
        canvas = np.full((h + hud_h, w, 3), 18, dtype=np.uint8)
        canvas[hud_h:, :] = img
        ox, oy = 12, 0
    else:
        canvas = img
        hud_w = min(w - 12, 920)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (6, 6), (6 + hud_w, 6 + hud_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
        ox, oy = 14, 6

    summary_line = (
        f"{model_label} | Frame #{eval_res.frame_id:04d} | "
        f"GT: {eval_res.gt_cardinality}  Pred: {eval_res.pred_cardinality} (|Err|:{eval_res.cardinality_error}) | "
        f"TP: {eval_res.tp}  FP: {eval_res.fp} "
        f"(BG:{eval_res.fp_background} LOC:{eval_res.fp_localization} CLS:{eval_res.fp_class_confusion} DUP:{eval_res.fp_duplicate})  "
        f"FN: {eval_res.fn} (S:{eval_res.fn_small}) | "
        f"Mean IoU: {eval_res.mean_iou:.3f}  F1: {eval_res.f1_score:.3f}  FPS: {fps_det:.1f}"
    )
    cv2.putText(canvas, summary_line, (ox, oy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)

    legend = [
        ("GT (box that)", COLOR_GT_MATCHED),
        ("YOLO TP", COLOR_PRED_TP),
        ("Vung giao IoU", COLOR_IOU_FILL),
        ("FN (bo sot)", COLOR_GT_MISSED),
        ("FP_BG", COLOR_PRED_FP_BG),
        ("FP_LOC (IoU<0.5)", COLOR_PRED_FP_LOC),
        ("FP_CLS", COLOR_PRED_FP_CLS),
        ("FP_DUP", COLOR_PRED_FP_DUP),
    ]
    lx = ox
    for text, col in legend:
        cv2.rectangle(canvas, (lx, oy + 31), (lx + 10, oy + 41), col, -1)
        cv2.putText(canvas, text, (lx + 14, oy + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        lx += 14 + tw + 16

    return canvas
