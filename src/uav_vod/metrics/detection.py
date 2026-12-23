"""Object detection evaluation metrics and error diagnostics for UAV videos.

Computes:
- IoU (Intersection over Union) & Mean IoU over matched TPs
- TP, FP, FN, Precision, Recall, F1-Score (FS)
- GT Object Cardinality, Predicted Cardinality, Cardinality Error (MAE)
- Detailed FP error taxonomy: background, localization, class confusion, duplicate
- Detailed FN scale breakdown: small (<32^2 px), medium (32^2..96^2), large (>=96^2)
- AP@0.50 (per-class, overall mAP@0.50, and small-object AP_S@0.50)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SMALL_AREA_MAX = 32.0 * 32.0    # 1,024 px^2 (COCO / VisDrone small-object definition)
MEDIUM_AREA_MAX = 96.0 * 96.0   # 9,216 px^2


def box_areas(boxes: np.ndarray) -> np.ndarray:
    """Compute areas of boxes in [x1, y1, x2, y2] format."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    w = np.clip(boxes[:, 2] - boxes[:, 0], a_min=0.0, a_max=None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], a_min=0.0, a_max=None)
    return (w * h).astype(np.float32)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    x_left = np.maximum(a[:, None, 0], b[None, :, 0])
    y_top = np.maximum(a[:, None, 1], b[None, :, 1])
    x_right = np.minimum(a[:, None, 2], b[None, :, 2])
    y_bottom = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.clip(x_right - x_left, a_min=0.0, a_max=None)
    inter_h = np.clip(y_bottom - y_top, a_min=0.0, a_max=None)
    inter = inter_w * inter_h

    area_a = box_areas(a)[:, None]
    area_b = box_areas(b)[None, :]
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def box_ioa_matrix(pred_boxes: np.ndarray, region_boxes: np.ndarray) -> np.ndarray:
    """Intersection over Prediction Area (IoA) used for VisDrone ignored regions."""
    if len(pred_boxes) == 0 or len(region_boxes) == 0:
        return np.zeros((len(pred_boxes), len(region_boxes)), dtype=np.float32)

    a = np.asarray(pred_boxes, dtype=np.float32)
    b = np.asarray(region_boxes, dtype=np.float32)

    x_left = np.maximum(a[:, None, 0], b[None, :, 0])
    y_top = np.maximum(a[:, None, 1], b[None, :, 1])
    x_right = np.minimum(a[:, None, 2], b[None, :, 2])
    y_bottom = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.clip(x_right - x_left, 0.0, None) * np.clip(y_bottom - y_top, 0.0, None)
    area_a = box_areas(a)[:, None]
    return np.where(area_a > 0.0, inter / np.maximum(area_a, 1e-9), 0.0).astype(np.float32)


@dataclass
class FrameEvalResult:
    """Per-frame evaluation metrics and detailed match statuses for visualization."""

    frame_id: int
    gt_cardinality: int
    pred_cardinality: int
    cardinality_error: int
    tp: int
    fp: int
    fn: int
    ignored_preds: int
    mean_iou: float
    precision: float
    recall: float
    f1_score: float

    # FP breakdown
    fp_background: int = 0
    fp_localization: int = 0
    fp_class_confusion: int = 0
    fp_duplicate: int = 0

    # FN scale breakdown
    fn_small: int = 0
    fn_medium: int = 0
    fn_large: int = 0

    # Per-prediction & per-GT arrays aligned with input arrays
    pred_statuses: List[str] = field(default_factory=list)
    pred_matched_ious: List[float] = field(default_factory=list)
    gt_matched: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    confusion_pairs: List[Tuple[int, int]] = field(default_factory=list)  # (pred_cls, gt_cls)
    tp_ious: List[float] = field(default_factory=list)


def evaluate_frame(
    frame_id: int,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    ignored_regions: Optional[np.ndarray] = None,
    iou_threshold: float = 0.50,
    ignore_class_ids: Iterable[int] = (),
    ignore_region_ioa_threshold: float = 0.50,
    loc_iou_min: float = 0.10,
) -> FrameEvalResult:
    """Evaluate predictions against ground truth on a single frame (greedy by confidence)."""
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    pred_classes = np.asarray(pred_classes, dtype=np.int64).reshape(-1)
    pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, dtype=np.int64).reshape(-1)

    ignore_set = set(int(c) for c in ignore_class_ids)
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)

    pred_statuses = ["ignored"] * n_pred
    pred_matched_ious = [0.0] * n_pred
    gt_matched = np.zeros((n_gt,), dtype=bool)

    iou_mat = box_iou_matrix(pred_boxes, gt_boxes)
    ioa_ign = (
        box_ioa_matrix(pred_boxes, np.asarray(ignored_regions, dtype=np.float32).reshape(-1, 4))
        if ignored_regions is not None and len(ignored_regions) > 0
        else np.zeros((n_pred, 0), dtype=np.float32)
    )

    order = np.argsort(-pred_scores, kind="mergesort")

    tp = 0
    fp = 0
    ignored_preds = 0
    fp_bg = fp_loc = fp_cls = fp_dup = 0
    tp_ious: List[float] = []
    confusion_pairs: List[Tuple[int, int]] = []

    for idx in order:
        p_cls = int(pred_classes[idx])
        if p_cls in ignore_set:
            pred_statuses[idx] = "ignored"
            ignored_preds += 1
            continue

        # 1. Try matching an unmatched same-class GT
        best_gt = -1
        best_iou = 0.0
        if n_gt > 0:
            same_cls_unmatched = np.where((gt_classes == p_cls) & (~gt_matched))[0]
            if len(same_cls_unmatched) > 0:
                ious = iou_mat[idx, same_cls_unmatched]
                local_best = int(np.argmax(ious))
                best_iou = float(ious[local_best])
                best_gt = int(same_cls_unmatched[local_best])

        if best_gt >= 0 and best_iou >= iou_threshold:
            gt_matched[best_gt] = True
            tp += 1
            tp_ious.append(best_iou)
            pred_statuses[idx] = "tp"
            pred_matched_ious[idx] = best_iou
            continue

        # 2. VisDrone ignored-region check (do not penalize FP inside ignored regions)
        if ioa_ign.shape[1] > 0 and float(np.max(ioa_ign[idx])) >= ignore_region_ioa_threshold:
            pred_statuses[idx] = "ignored"
            ignored_preds += 1
            continue

        # 3. Otherwise it is an FP — diagnose exact FP subtype
        fp += 1
        max_any_iou = float(np.max(iou_mat[idx])) if n_gt > 0 else 0.0
        pred_matched_ious[idx] = max_any_iou

        same_cls_all = np.where(gt_classes == p_cls)[0] if n_gt > 0 else np.array([], dtype=np.int64)
        max_same_iou = float(np.max(iou_mat[idx, same_cls_all])) if len(same_cls_all) > 0 else 0.0

        diff_cls_all = np.where(gt_classes != p_cls)[0] if n_gt > 0 else np.array([], dtype=np.int64)
        if len(diff_cls_all) > 0:
            diff_ious = iou_mat[idx, diff_cls_all]
            diff_best_loc = int(np.argmax(diff_ious))
            max_diff_iou = float(diff_ious[diff_best_loc])
            best_diff_gt_cls = int(gt_classes[diff_cls_all[diff_best_loc]])
        else:
            max_diff_iou = 0.0
            best_diff_gt_cls = -1

        if max_same_iou >= iou_threshold:
            fp_dup += 1
            pred_statuses[idx] = "fp_dup"
        elif max_diff_iou >= iou_threshold:
            fp_cls += 1
            pred_statuses[idx] = "fp_cls"
            confusion_pairs.append((p_cls, best_diff_gt_cls))
        elif max_same_iou >= loc_iou_min or max_any_iou >= loc_iou_min:
            fp_loc += 1
            pred_statuses[idx] = "fp_loc"
        else:
            fp_bg += 1
            pred_statuses[idx] = "fp_bg"

    # 4. Missed GTs (FN) categorized by object scale
    fn = int(n_gt - tp)
    fn_small = fn_medium = fn_large = 0
    if fn > 0:
        unmatched_areas = box_areas(gt_boxes[~gt_matched])
        fn_small = int(np.sum(unmatched_areas < SMALL_AREA_MAX))
        fn_medium = int(np.sum((unmatched_areas >= SMALL_AREA_MAX) & (unmatched_areas < MEDIUM_AREA_MAX)))
        fn_large = int(np.sum(unmatched_areas >= MEDIUM_AREA_MAX))

    pred_card = tp + fp
    card_err = abs(pred_card - n_gt)
    precision = tp / pred_card if pred_card > 0 else (1.0 if n_gt == 0 else 0.0)
    recall = tp / n_gt if n_gt > 0 else (1.0 if pred_card == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(tp_ious)) if tp_ious else 0.0

    return FrameEvalResult(
        frame_id=frame_id,
        gt_cardinality=n_gt,
        pred_cardinality=pred_card,
        cardinality_error=card_err,
        tp=tp,
        fp=fp,
        fn=fn,
        ignored_preds=ignored_preds,
        mean_iou=mean_iou,
        precision=precision,
        recall=recall,
        f1_score=f1,
        fp_background=fp_bg,
        fp_localization=fp_loc,
        fp_class_confusion=fp_cls,
        fp_duplicate=fp_dup,
        fn_small=fn_small,
        fn_medium=fn_medium,
        fn_large=fn_large,
        pred_statuses=pred_statuses,
        pred_matched_ious=pred_matched_ious,
        gt_matched=gt_matched,
        confusion_pairs=confusion_pairs,
        tp_ious=tp_ious,
    )


def compute_ap(tp_flags: Sequence[int], scores: Sequence[float], num_gt: int) -> float:
    """Compute Average Precision using all-point monotonic precision interpolation."""
    if num_gt <= 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0

    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    tp_sorted = np.asarray(tp_flags, dtype=np.float64)[order]
    fp_sorted = 1.0 - tp_sorted

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)

    recalls = tp_cum / float(num_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class VideoEvaluationAccumulator:
    """Accumulates frame-level detections across a video sequence for dataset-level metrics."""

    def __init__(self, class_names: Sequence[str], iou_threshold: float = 0.50) -> None:
        self.class_names = list(class_names)
        self.iou_threshold = iou_threshold
        self.frame_results: List[FrameEvalResult] = []
        self.cls_tp_flags: Dict[int, List[int]] = defaultdict(list)
        self.cls_scores: Dict[int, List[float]] = defaultdict(list)
        self.cls_gt_count: Counter[int] = Counter()
        self.cls_tp_count: Counter[int] = Counter()
        self.cls_fp_count: Counter[int] = Counter()
        self.small_gt_total = 0
        self.small_tp_total = 0
        self.small_fn_total = 0
        self.confusion_counter: Counter[Tuple[int, int]] = Counter()
        self.all_tp_ious: List[float] = []

    def add_frame(
        self,
        res: FrameEvalResult,
        pred_classes: np.ndarray,
        pred_scores: np.ndarray,
        gt_boxes: np.ndarray,
        gt_classes: np.ndarray,
    ) -> None:
        """Record one evaluated frame into sequence-wide accumulators."""
        self.frame_results.append(res)
        self.all_tp_ious.extend(res.tp_ious)
        for pair in res.confusion_pairs:
            self.confusion_counter[pair] += 1

        # Per-class GT counts & small-object GT counts
        areas = box_areas(gt_boxes)
        small_mask = areas < SMALL_AREA_MAX
        self.small_gt_total += int(np.sum(small_mask))
        self.small_tp_total += int(np.sum(small_mask & res.gt_matched))
        self.small_fn_total += int(res.fn_small)

        for c in gt_classes:
            self.cls_gt_count[int(c)] += 1

        for idx, status in enumerate(res.pred_statuses):
            if status == "ignored":
                continue
            cls_id = int(pred_classes[idx])
            score = float(pred_scores[idx])
            is_tp = 1 if status == "tp" else 0
            self.cls_tp_flags[cls_id].append(is_tp)
            self.cls_scores[cls_id].append(score)
            if is_tp:
                self.cls_tp_count[cls_id] += 1
            else:
                self.cls_fp_count[cls_id] += 1

    def summarize(self) -> Dict[str, object]:
        """Compute full sequence-level metrics dictionary."""
        n_frames = len(self.frame_results)
        total_gt = sum(r.gt_cardinality for r in self.frame_results)
        total_pred = sum(r.pred_cardinality for r in self.frame_results)
        total_tp = sum(r.tp for r in self.frame_results)
        total_fp = sum(r.fp for r in self.frame_results)
        total_fn = sum(r.fn for r in self.frame_results)
        total_ignored = sum(r.ignored_preds for r in self.frame_results)
        card_mae = float(np.mean([r.cardinality_error for r in self.frame_results])) if n_frames else 0.0

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / total_gt if total_gt > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mean_iou = float(np.mean(self.all_tp_ious)) if self.all_tp_ious else 0.0

        per_class = {}
        valid_aps = []
        for cid, cname in enumerate(self.class_names):
            gt_c = int(self.cls_gt_count.get(cid, 0))
            tp_c = int(self.cls_tp_count.get(cid, 0))
            fp_c = int(self.cls_fp_count.get(cid, 0))
            fn_c = gt_c - tp_c
            ap_c = compute_ap(self.cls_tp_flags[cid], self.cls_scores[cid], gt_c)
            if not np.isnan(ap_c):
                valid_aps.append(ap_c)
            p_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
            r_c = tp_c / gt_c if gt_c > 0 else 0.0
            f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
            per_class[cname] = {
                "gt_cardinality": gt_c,
                "tp": tp_c,
                "fp": fp_c,
                "fn": fn_c,
                "precision": round(p_c, 4),
                "recall": round(r_c, 4),
                "f1_score": round(f1_c, 4),
                "ap50": None if np.isnan(ap_c) else round(ap_c, 4),
            }

        map50 = float(np.mean(valid_aps)) if valid_aps else 0.0
        small_recall = self.small_tp_total / self.small_gt_total if self.small_gt_total > 0 else 0.0

        fp_breakdown = {
            "background": sum(r.fp_background for r in self.frame_results),
            "localization": sum(r.fp_localization for r in self.frame_results),
            "class_confusion": sum(r.fp_class_confusion for r in self.frame_results),
            "duplicate": sum(r.fp_duplicate for r in self.frame_results),
        }
        fn_scale_breakdown = {
            "small_lt_32x32": sum(r.fn_small for r in self.frame_results),
            "medium_32x32_to_96x96": sum(r.fn_medium for r in self.frame_results),
            "large_ge_96x96": sum(r.fn_large for r in self.frame_results),
        }

        top_confusions = [
            {
                "pred_class": self.class_names[p] if p < len(self.class_names) else str(p),
                "gt_class": self.class_names[g] if g < len(self.class_names) else str(g),
                "count": cnt,
            }
            for (p, g), cnt in self.confusion_counter.most_common(10)
        ]

        return {
            "num_frames": n_frames,
            "iou_threshold": self.iou_threshold,
            "gt_object_cardinality_total": total_gt,
            "gt_object_cardinality_avg_per_frame": round(total_gt / max(n_frames, 1), 2),
            "pred_cardinality_total": total_pred,
            "cardinality_mae_per_frame": round(card_mae, 2),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "ignored_predictions": total_ignored,
            "mean_iou_tp": round(mean_iou, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "map50": round(map50, 4),
            "small_object_gt_total": self.small_gt_total,
            "small_object_tp_total": self.small_tp_total,
            "small_object_recall": round(small_recall, 4),
            "fp_breakdown": fp_breakdown,
            "fn_scale_breakdown": fn_scale_breakdown,
            "top_class_confusions": top_confusions,
            "per_class": per_class,
        }
