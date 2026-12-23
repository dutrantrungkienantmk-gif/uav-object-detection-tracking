"""Unit tests for VisDrone-VID YOLO dataset preparation and split safeguards."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from uav_vod.datasets.prepare_yolo import (
    SequenceEntry,
    boxes_xyxy_to_yolo,
    compute_repeat_factors,
    mask_ignored_regions,
    prepare_visdrone_vid_dataset,
    split_sequences_by_ratio,
    verify_no_sequence_leakage,
)


def test_boxes_xyxy_to_yolo_clips_and_filters() -> None:
    boxes = np.array(
        [
            [10.0, 20.0, 110.0, 70.0],    # valid: cx=60/200=0.3, cy=45/100=0.45, w=0.5, h=0.5
            [-10.0, 0.0, 10.0, 10.0],     # clipped to [0, 0, 10, 10] -> valid
            [50.0, 50.0, 51.0, 55.0],     # width=1.0 < min_box_px=2.0 -> filtered
        ],
        dtype=np.float32,
    )
    classes = np.array([3, 0, 4], dtype=np.int64)
    lines = boxes_xyxy_to_yolo(boxes, classes, img_w=200, img_h=100, min_box_px=2.0)
    assert len(lines) == 2
    assert lines[0] == "3 0.300000 0.450000 0.500000 0.500000"
    assert lines[1] == "0 0.025000 0.050000 0.050000 0.100000"


def test_mask_ignored_regions_preserves_input_and_fills_gray() -> None:
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    ignored = np.array([[10.0, 10.0, 30.0, 25.0]], dtype=np.float32)
    masked = mask_ignored_regions(img, ignored, fill_value=114)

    # Input image must not be mutated
    assert int(img[15, 15, 0]) == 255
    assert int(masked[15, 15, 0]) == 114
    assert int(masked[5, 5, 0]) == 255


def test_split_sequences_by_ratio_70_10_20_and_zero_leakage() -> None:
    entries_80 = [
        SequenceEntry("train", f"uav_{i:03d}", Path(f"s_{i}"), Path(f"a_{i}.txt"))
        for i in range(80)
    ]
    splits = split_sequences_by_ratio(entries_80, 0.70, 0.10, 0.20, seed=42)
    assert len(splits["train"]) == 56
    assert len(splits["val"]) == 8
    assert len(splits["test"]) == 16
    verify_no_sequence_leakage(splits)

    # Deterministic across calls with same seed
    splits_repeat = split_sequences_by_ratio(entries_80, 0.70, 0.10, 0.20, seed=42)
    assert [e.seq_name for e in splits["train"]] == [e.seq_name for e in splits_repeat["train"]]

    entries_10 = entries_80[:10]
    splits_10 = split_sequences_by_ratio(entries_10, 0.70, 0.10, 0.20, seed=7)
    assert len(splits_10["train"]) == 7
    assert len(splits_10["val"]) == 1
    assert len(splits_10["test"]) == 2


def test_verify_no_sequence_leakage_raises_on_overlap() -> None:
    with pytest.raises(ValueError, match="Temporal leakage"):
        verify_no_sequence_leakage({"train": ["seq_a", "seq_b"], "val": ["seq_b"], "test": ["seq_c"]})


def test_compute_repeat_factors_oversamples_rare_classes() -> None:
    # 99 frames with class 3 (car), 1 frame with class 8 (bus) -> bus freq = 0.01 < 0.05
    frame_classes = [{3} for _ in range(99)] + [{3, 8}]
    repeats, class_map = compute_repeat_factors(frame_classes, freq_threshold=0.05, max_repeat=3)
    assert len(repeats) == 100
    assert all(r == 1 for r in repeats[:99])
    assert repeats[99] == 3  # ceil(sqrt(0.05 / 0.01)) = ceil(2.236) = 3
    assert class_map[3] == 1.0
    assert class_map[8] > 2.0


def _write_synthetic_sequence(
    split_root: Path,
    seq_name: str,
    num_frames: int,
    cat_id: int,
    include_ignored: bool = False,
) -> None:
    seq_dir = split_root / "sequences" / seq_name
    ann_dir = split_root / "annotations"
    seq_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    ann_lines = []
    for fid in range(1, num_frames + 1):
        img = np.full((100, 200, 3), 240, dtype=np.uint8)
        cv2.imwrite(str(seq_dir / f"{fid:07d}.jpg"), img)
        # VisDrone format: frame,target,x,y,w,h,score,category,trunc,occ
        ann_lines.append(f"{fid},1,20,20,40,30,1,{cat_id},0,0")
        if include_ignored:
            ann_lines.append(f"{fid},2,120,10,50,40,0,0,0,0")
    (ann_dir / f"{seq_name}.txt").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")


def test_prepare_visdrone_vid_dataset_end_to_end(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_root = tmp_path / "processed"

    # Official splits: 2 train sequences (car + rare bus), 1 val sequence, 1 test sequence
    _write_synthetic_sequence(raw_root / "VisDrone2019-VID-train", "seq_train_car", 20, cat_id=4, include_ignored=True)
    _write_synthetic_sequence(raw_root / "VisDrone2019-VID-train", "seq_train_bus", 4, cat_id=9, include_ignored=False)
    _write_synthetic_sequence(raw_root / "VisDrone2019-VID-val", "seq_val_1", 5, cat_id=4, include_ignored=True)
    _write_synthetic_sequence(raw_root / "VisDrone2019-VID-test-dev", "seq_test_1", 6, cat_id=5, include_ignored=True)

    manifest = prepare_visdrone_vid_dataset(
        raw_root=raw_root,
        output_root=out_root,
        split_mode="official",
        train_stride=4,
        val_stride=1,
        test_stride=1,
        mask_ignored_train=True,
        repeat_threshold=0.25,
        max_repeat=3,
        link_mode="copy",
        dry_run=False,
    )

    # Train: ceil(20/4)=5 frames from seq_train_car + ceil(4/4)=1 frame from seq_train_bus = 6 frames
    assert manifest["splits"]["train"]["num_frames"] == 6
    assert manifest["splits"]["val"]["num_frames"] == 5
    assert manifest["splits"]["test"]["num_frames"] == 6
    assert manifest["splits"]["train"]["masked_frames"] == 5
    assert manifest["splits"]["val"]["masked_frames"] == 0
    assert manifest["splits"]["test"]["masked_frames"] == 0

    # Verify train frame was actually masked in ignored region, while val frame stayed unmasked
    train_img = cv2.imread(str(out_root / "train" / "images" / "seq_train_car_0000001.jpg"))
    val_img = cv2.imread(str(out_root / "val" / "images" / "seq_val_1_0000001.jpg"))
    assert train_img is not None and val_img is not None
    assert abs(int(train_img[25, 140, 0]) - 114) <= 5
    assert int(val_img[25, 140, 0]) >= 230

    # Verify YOLO label content (cat 4 -> class 3 'car')
    lbl_text = (out_root / "train" / "labels" / "seq_train_car_0000001.txt").read_text(encoding="utf-8").strip()
    assert lbl_text == "3 0.200000 0.350000 0.200000 0.300000"

    # Verify train_balanced.txt oversamples rare bus frame without duplicating files
    balanced_lines = (out_root / "train_balanced.txt").read_text(encoding="utf-8").strip().splitlines()
    bus_entries = [ln for ln in balanced_lines if "seq_train_bus" in ln]
    assert len(bus_entries) >= 2
    assert len(list((out_root / "train" / "images").glob("*.jpg"))) == 6

    # Verify manifest JSON and class distribution CSV
    saved_manifest = json.loads((out_root / "annotations" / "split_manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest["leakage_verified"] is True
    with (out_root / "annotations" / "class_distribution.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    car_row = next(r for r in rows if r["class_name"] == "car")
    assert int(car_row["train_boxes"]) == 5
    assert int(car_row["val_boxes"]) == 5


def test_project_yaml_configs_load_cleanly() -> None:
    ds_cfg = yaml.safe_load(Path("configs/visdrone_vid.yaml").read_text(encoding="utf-8"))
    assert ds_cfg["nc"] == 10
    assert len(ds_cfg["names"]) == 10
    assert ds_cfg["train"] == "train_balanced.txt"

    models_cfg = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    assert "yolo11m_visdrone" in models_cfg["models"]

    tr_cfg = yaml.safe_load(Path("configs/train_yolo11m_vid.yaml").read_text(encoding="utf-8"))
    assert tr_cfg["split_protocol"]["split_mode"] == "official"
    assert tr_cfg["split_protocol"]["target_ratios"] == [0.70, 0.10, 0.20]
    assert tr_cfg["train"]["imgsz"] == 1280
    assert tr_cfg["train"]["data"] == "configs/visdrone_vid.yaml"

    eval_cfg = yaml.safe_load(Path("configs/eval.yaml").read_text(encoding="utf-8"))
    assert "hota" in eval_cfg["evaluation"]["tracking_metrics"]

    custom_cfg = yaml.safe_load(Path("configs/visdrone_custom.yaml").read_text(encoding="utf-8"))
    assert custom_cfg["nc"] == 6
    assert [custom_cfg["names"][i] for i in range(6)] == [
        "person",
        "boat",
        "motorbike",
        "bicycle",
        "truck",
        "car",
    ]
