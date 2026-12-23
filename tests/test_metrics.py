"""Unit tests for detection metrics, error diagnostics, and VisDrone-VID parser."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from uav_vod.datasets.visdrone_vid import (
    VISDRONE_CLASSES,
    load_visdrone_vid_annotations,
)
from uav_vod.metrics.detection import (
    VideoEvaluationAccumulator,
    box_iou_matrix,
    compute_ap,
    evaluate_frame,
)


def test_box_iou_matrix_exact_values() -> None:
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float32)
    iou = box_iou_matrix(a, b)
    assert iou.shape == (3, 2)
    assert math.isclose(float(iou[0, 0]), 1.0, abs_tol=1e-6)
    # Overlap = 5x10 = 50; Union = 100 + 100 - 50 = 150 -> 1/3
    assert math.isclose(float(iou[0, 1]), 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(float(iou[2, 0]), 0.0, abs_tol=1e-6)


def test_evaluate_frame_tp_fp_taxonomy_fn_and_cardinality() -> None:
    # 5 GT objects:
    # GT 0: car [0,0,50,50] (matched TP + duplicate FP)
    # GT 1: car [100,0,150,50] (matched TP)
    # GT 2: van [200,0,250,50] (predicted as car -> class confusion FP + missed GT 2 FN)
    # GT 3: car [300,0,350,50] (predicted with low IoU 0.25 -> localization FP + missed GT 3 FN)
    # GT 4: pedestrian [400,0,410,20] (area 200 < 1024 -> missed small-object FN)
    gt_boxes = np.array(
        [
            [0, 0, 50, 50],
            [100, 0, 150, 50],
            [200, 0, 250, 50],
            [300, 0, 350, 50],
            [400, 0, 410, 20],
        ],
        dtype=np.float32,
    )
    gt_classes = np.array([3, 3, 4, 3, 0], dtype=np.int64)

    pred_boxes = np.array(
        [
            [0, 0, 50, 50],       # TP on GT 0 (IoU=1.0)
            [2, 2, 50, 50],       # Duplicate FP on GT 0 (lower score)
            [100, 0, 150, 50],    # TP on GT 1 (IoU=1.0)
            [200, 0, 250, 50],    # Wrong class (car vs van) -> class confusion FP
            [330, 0, 380, 50],    # IoU = 20*50 / (2500+2500-1000) = 1000/4000 = 0.25 -> loc FP
            [500, 500, 540, 540], # Pure background FP
            [600, 600, 640, 640], # Ignored class id (10: others)
        ],
        dtype=np.float32,
    )
    pred_classes = np.array([3, 3, 3, 3, 3, 3, 10], dtype=np.int64)
    pred_scores = np.array([0.95, 0.80, 0.90, 0.85, 0.70, 0.60, 0.99], dtype=np.float32)

    res = evaluate_frame(
        frame_id=1,
        pred_boxes=pred_boxes,
        pred_classes=pred_classes,
        pred_scores=pred_scores,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
        iou_threshold=0.50,
        ignore_class_ids=[10],
    )

    assert res.gt_cardinality == 5
    assert res.pred_cardinality == 6  # 7 preds minus 1 ignored class
    assert res.cardinality_error == 1
    assert res.ignored_preds == 1
    assert res.tp == 2
    assert res.fp == 4
    assert res.fn == 3
    assert res.fp_duplicate == 1
    assert res.fp_class_confusion == 1
    assert res.fp_localization == 1
    assert res.fp_background == 1
    assert res.fn_small == 1
    assert res.fn_medium == 2
    assert res.fn_large == 0
    assert math.isclose(res.mean_iou, 1.0, abs_tol=1e-6)
    assert math.isclose(res.precision, 2.0 / 6.0, abs_tol=1e-6)
    assert math.isclose(res.recall, 2.0 / 5.0, abs_tol=1e-6)
    assert res.confusion_pairs == [(3, 4)]


def test_ignored_region_prevents_false_positive() -> None:
    gt_boxes = np.zeros((0, 4), dtype=np.float32)
    gt_classes = np.zeros((0,), dtype=np.int64)
    ignored = np.array([[10, 10, 100, 100]], dtype=np.float32)

    pred_boxes = np.array([[20, 20, 60, 60], [200, 200, 240, 240]], dtype=np.float32)
    pred_classes = np.array([3, 3], dtype=np.int64)
    pred_scores = np.array([0.9, 0.8], dtype=np.float32)

    res = evaluate_frame(
        frame_id=1,
        pred_boxes=pred_boxes,
        pred_classes=pred_classes,
        pred_scores=pred_scores,
        gt_boxes=gt_boxes,
        gt_classes=gt_classes,
        ignored_regions=ignored,
    )
    assert res.ignored_preds == 1
    assert res.fp == 1
    assert res.pred_statuses == ["ignored", "fp_bg"]


def test_compute_ap_and_accumulator() -> None:
    # Perfect ordering: 2 TPs then 1 FP with 2 total GT -> AP = 1.0
    assert math.isclose(compute_ap([1, 1, 0], [0.9, 0.8, 0.3], num_gt=2), 1.0, abs_tol=1e-6)

    acc = VideoEvaluationAccumulator(VISDRONE_CLASSES, iou_threshold=0.50)
    gt_boxes = np.array([[0, 0, 20, 20]], dtype=np.float32)
    gt_classes = np.array([3], dtype=np.int64)
    pred_boxes = np.array([[0, 0, 20, 20]], dtype=np.float32)
    pred_classes = np.array([3], dtype=np.int64)
    pred_scores = np.array([0.9], dtype=np.float32)

    res = evaluate_frame(1, pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes)
    acc.add_frame(res, pred_classes, pred_scores, gt_boxes, gt_classes)
    summary = acc.summarize()
    assert summary["tp"] == 1
    assert summary["fp"] == 0
    assert summary["fn"] == 0
    assert summary["gt_object_cardinality_total"] == 1
    assert summary["small_object_recall"] == 1.0
    assert summary["map50"] == 1.0


def test_visdrone_sample_annotation_loads_cleanly(tmp_path: Path) -> None:
    sample_ann = tmp_path / "sample_seq.txt"
    sample_ann.write_text(
        "1,1,10,20,40,30,1,4,0,0\n"
        "1,2,100,100,50,50,0,0,0,0\n"
        "2,1,14,22,40,30,1,4,0,0\n",
        encoding="utf-8",
    )
    gt_map = load_visdrone_vid_annotations(sample_ann)
    assert len(gt_map) == 2
    assert gt_map[1].cardinality == 1
    assert len(gt_map[1].ignored_regions) == 1
    assert np.all((gt_map[1].classes >= 0) & (gt_map[1].classes <= 9))
