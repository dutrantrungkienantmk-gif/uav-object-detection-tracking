"""Prepare VisDrone-VID raw sequences into YOLO-format train/val/test datasets.

Key safeguards for Video Object Detection:
- Sequence-level splits only (zero temporal leakage across train/val/test).
- Official VisDrone2019-VID split mapping by default:
    VisDrone2019-VID-train    (56 sequences, ~70.0%) -> train
    VisDrone2019-VID-val      ( 7 sequences,  ~8.8%) -> val
    VisDrone2019-VID-test-dev (17 sequences, ~21.2%) -> test
- Temporal subsampling (`train_stride`) on train frames while retaining 100% of
  val and test frames (`val_stride=1`, `test_stride=1`).
- Optional neutral-gray masking of VisDrone `ignored_regions` on train frames only.
- Repeat-factor oversampling manifest (`train_balanced.txt`) for rare classes
  without duplicating image files on disk.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

from uav_vod.datasets.visdrone_vid import (
    VISDRONE_CLASSES,
    empty_frame_gt,
    list_sequence_frames,
    load_visdrone_vid_annotations,
)

OFFICIAL_SPLIT_DIRS: Dict[str, str] = {
    "train": "VisDrone2019-VID-train",
    "val": "VisDrone2019-VID-val",
    "test": "VisDrone2019-VID-test-dev",
}


@dataclass(frozen=True)
class SequenceEntry:
    """Metadata pointing to one raw VisDrone-VID sequence and its annotation file."""

    source_split: str
    seq_name: str
    seq_dir: Path
    annotation_file: Path


def _resolve_split_root(raw_root: Path, folder_name: str) -> Path | None:
    """Handle both `raw_root/<split>/sequences` and nested `raw_root/<split>/<split>/sequences`."""
    direct = raw_root / folder_name
    if (direct / "sequences").is_dir() and (direct / "annotations").is_dir():
        return direct
    nested = direct / folder_name
    if (nested / "sequences").is_dir() and (nested / "annotations").is_dir():
        return nested
    return None


def discover_raw_sequences(
    raw_root: Path | str,
    split_dirs: Mapping[str, str] = OFFICIAL_SPLIT_DIRS,
) -> Dict[str, List[SequenceEntry]]:
    """Discover all valid local VisDrone-VID sequences that have both frames and GT `.txt`."""
    raw_root = Path(raw_root)
    discovered: Dict[str, List[SequenceEntry]] = {"train": [], "val": [], "test": []}

    for split_name, folder_name in split_dirs.items():
        split_root = _resolve_split_root(raw_root, folder_name)
        if split_root is None:
            continue
        seq_root = split_root / "sequences"
        ann_root = split_root / "annotations"
        for seq_dir in sorted(p for p in seq_root.iterdir() if p.is_dir()):
            ann_file = ann_root / f"{seq_dir.name}.txt"
            if not ann_file.is_file():
                continue
            if not any(seq_dir.glob("*.jpg")):
                continue
            discovered[split_name].append(
                SequenceEntry(
                    source_split=split_name,
                    seq_name=seq_dir.name,
                    seq_dir=seq_dir,
                    annotation_file=ann_file,
                )
            )
    return discovered


def verify_no_sequence_leakage(splits: Mapping[str, Sequence[SequenceEntry | str]]) -> None:
    """Raise ValueError if any sequence name appears in more than one split."""
    seen: Dict[str, str] = {}
    duplicates: List[str] = []
    for split_name, entries in splits.items():
        for item in entries:
            name = item.seq_name if isinstance(item, SequenceEntry) else str(item)
            if name in seen and seen[name] != split_name:
                duplicates.append(f"{name} ({seen[name]} & {split_name})")
            seen[name] = split_name
    if duplicates:
        raise ValueError(f"Temporal leakage detected across splits: {', '.join(duplicates)}")


def split_sequences_by_ratio(
    entries: Sequence[SequenceEntry],
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, List[SequenceEntry]]:
    """Deterministically split a pool of sequences into train/val/test without leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0.0:
        raise ValueError("Split ratios must sum to a positive value.")
    tr = train_ratio / total_ratio
    va = val_ratio / total_ratio

    pool = sorted(entries, key=lambda e: e.seq_name)
    rng = random.Random(seed)
    rng.shuffle(pool)

    n = len(pool)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n < 3:
        return {
            "train": pool[:1],
            "val": pool[1:2],
            "test": pool[2:],
        }

    n_val = max(1, int(round(n * va))) if val_ratio > 0 else 0
    n_test = max(1, int(round(n * (1.0 - tr - va)))) if test_ratio > 0 else 0
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        rem = n - 1
        n_val = min(n_val, max(1, rem // 2)) if val_ratio > 0 else 0
        n_test = rem - n_val

    result = {
        "train": sorted(pool[:n_train], key=lambda e: e.seq_name),
        "val": sorted(pool[n_train : n_train + n_val], key=lambda e: e.seq_name),
        "test": sorted(pool[n_train + n_val :], key=lambda e: e.seq_name),
    }
    verify_no_sequence_leakage(result)
    return result


def boxes_xyxy_to_yolo(
    boxes_xyxy: np.ndarray,
    classes: np.ndarray,
    img_w: int,
    img_h: int,
    min_box_px: float = 2.0,
) -> List[str]:
    """Convert pixel `[x1, y1, x2, y2]` boxes to normalized YOLO label lines."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image dimensions: {img_w}x{img_h}")
    if len(boxes_xyxy) == 0:
        return []

    lines: List[str] = []
    inv_w = 1.0 / float(img_w)
    inv_h = 1.0 / float(img_h)

    for box, cls_id in zip(boxes_xyxy, classes):
        x1 = float(np.clip(box[0], 0.0, img_w))
        y1 = float(np.clip(box[1], 0.0, img_h))
        x2 = float(np.clip(box[2], 0.0, img_w))
        y2 = float(np.clip(box[3], 0.0, img_h))
        bw = x2 - x1
        bh = y2 - y1
        if bw < min_box_px or bh < min_box_px:
            continue
        cx = (x1 + x2) * 0.5 * inv_w
        cy = (y1 + y2) * 0.5 * inv_h
        nw = bw * inv_w
        nh = bh * inv_h
        lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def mask_ignored_regions(
    img_bgr: np.ndarray,
    ignored_regions: np.ndarray,
    fill_value: int = 114,
) -> np.ndarray:
    """Fill VisDrone ignored regions with neutral gray on a copy of the frame."""
    if len(ignored_regions) == 0:
        return img_bgr.copy()

    out = img_bgr.copy()
    h, w = out.shape[:2]
    for region in ignored_regions:
        x1 = max(0, min(w, int(math.floor(float(region[0])))))
        y1 = max(0, min(h, int(math.floor(float(region[1])))))
        x2 = max(0, min(w, int(math.ceil(float(region[2])))))
        y2 = max(0, min(h, int(math.ceil(float(region[3])))))
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = fill_value
    return out


def compute_repeat_factors(
    frame_class_sets: Sequence[Iterable[int]],
    freq_threshold: float = 0.05,
    max_repeat: int = 3,
) -> Tuple[List[int], Dict[int, float]]:
    """Compute per-frame LVIS-style repeat factors to oversample rare classes.

    For each class c with frame frequency f_c = count_frames(c) / N:
        r_c = max(1.0, sqrt(freq_threshold / f_c))
    Each frame i gets repeat factor:
        R_i = min(max_repeat, ceil(max_{c in frame_i} r_c))
    """
    n_frames = len(frame_class_sets)
    if n_frames == 0:
        return [], {}
    if max_repeat < 1:
        raise ValueError("max_repeat must be >= 1")

    unique_sets = [set(int(c) for c in cls_iter) for cls_iter in frame_class_sets]
    class_frame_counts: Dict[int, int] = {}
    for cls_set in unique_sets:
        for cid in cls_set:
            class_frame_counts[cid] = class_frame_counts.get(cid, 0) + 1

    class_repeat: Dict[int, float] = {}
    for cid, cnt in class_frame_counts.items():
        freq = cnt / float(n_frames)
        if freq_threshold > 0.0 and freq < freq_threshold:
            class_repeat[cid] = min(float(max_repeat), math.sqrt(freq_threshold / freq))
        else:
            class_repeat[cid] = 1.0

    frame_repeats: List[int] = []
    for cls_set in unique_sets:
        if not cls_set:
            frame_repeats.append(1)
            continue
        raw_r = max(class_repeat[cid] for cid in cls_set)
        frame_repeats.append(min(max_repeat, max(1, int(math.ceil(raw_r)))))
    return frame_repeats, class_repeat


def _place_image(src: Path, dst: Path, link_mode: str) -> None:
    """Place an unmodified image into destination using hardlink or copy."""
    if dst.exists():
        dst.unlink()
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def prepare_visdrone_vid_dataset(
    raw_root: Path | str,
    output_root: Path | str,
    split_mode: str = "official",
    ratios: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    seed: int = 42,
    train_stride: int = 4,
    val_stride: int = 1,
    test_stride: int = 1,
    mask_ignored_train: bool = True,
    repeat_threshold: float = 0.05,
    max_repeat: int = 3,
    min_box_px: float = 2.0,
    link_mode: str = "hardlink",
    dry_run: bool = False,
) -> Dict[str, object]:
    """Convert raw VisDrone-VID sequences into Ultralytics YOLO format + manifests.

    Returns a structured manifest dict summarizing splits, frame counts, class
    cardinalities, and repeat-factor statistics.
    """
    if split_mode not in ("official", "ratio"):
        raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected 'official' or 'ratio'.")
    if train_stride < 1 or val_stride < 1 or test_stride < 1:
        raise ValueError("All stride values must be >= 1.")

    raw_root = Path(raw_root)
    output_root = Path(output_root)

    discovered = discover_raw_sequences(raw_root)
    if split_mode == "official":
        splits = discovered
        verify_no_sequence_leakage(splits)
    else:
        all_entries = discovered["train"] + discovered["val"] + discovered["test"]
        splits = split_sequences_by_ratio(
            all_entries,
            train_ratio=ratios[0],
            val_ratio=ratios[1],
            test_ratio=ratios[2],
            seed=seed,
        )

    strides = {"train": train_stride, "val": val_stride, "test": test_stride}
    split_frame_paths: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_class_counts: Dict[str, Dict[str, int]] = {
        s: {cname: 0 for cname in VISDRONE_CLASSES} for s in ("train", "val", "test")
    }
    split_masked_frames: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    train_frame_class_sets: List[set[int]] = []

    if not dry_run:
        for split_name in ("train", "val", "test"):
            (output_root / split_name / "images").mkdir(parents=True, exist_ok=True)
            (output_root / split_name / "labels").mkdir(parents=True, exist_ok=True)
        (output_root / "annotations").mkdir(parents=True, exist_ok=True)

    for split_name in ("train", "val", "test"):
        stride = strides[split_name]
        img_out_dir = output_root / split_name / "images"
        lbl_out_dir = output_root / split_name / "labels"

        for entry in splits[split_name]:
            gt_map = load_visdrone_vid_annotations(entry.annotation_file)
            frames = list_sequence_frames(entry.seq_dir)
            if not frames:
                continue

            # Read resolution once from the first frame; verify per-frame only when writing masked images
            first_img = cv2.imread(str(frames[0][1]))
            if first_img is None:
                raise RuntimeError(f"Could not read frame: {frames[0][1]}")
            seq_h, seq_w = first_img.shape[:2]

            for idx, (fid, img_path) in enumerate(frames):
                if idx % stride != 0:
                    continue
                gt = gt_map.get(fid, empty_frame_gt(fid))
                stem = f"{entry.seq_name}_{fid:07d}"
                rel_img_path = f"./{split_name}/images/{stem}.jpg"
                split_frame_paths[split_name].append(rel_img_path)

                yolo_lines = boxes_xyxy_to_yolo(
                    gt.boxes, gt.classes, seq_w, seq_h, min_box_px=min_box_px
                )
                present_classes: set[int] = set()
                for line in yolo_lines:
                    cid = int(line.split(" ", 1)[0])
                    if 0 <= cid < len(VISDRONE_CLASSES):
                        split_class_counts[split_name][VISDRONE_CLASSES[cid]] += 1
                        present_classes.add(cid)

                if split_name == "train":
                    train_frame_class_sets.append(present_classes)

                should_mask = split_name == "train" and mask_ignored_train and len(gt.ignored_regions) > 0
                if should_mask:
                    split_masked_frames[split_name] += 1

                if dry_run:
                    continue

                dst_img = img_out_dir / f"{stem}.jpg"
                dst_lbl = lbl_out_dir / f"{stem}.txt"

                if should_mask:
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is None:
                        raise RuntimeError(f"Could not read frame: {img_path}")
                    if img_bgr.shape[0] != seq_h or img_bgr.shape[1] != seq_w:
                        yolo_lines = boxes_xyxy_to_yolo(
                            gt.boxes, gt.classes, img_bgr.shape[1], img_bgr.shape[0], min_box_px=min_box_px
                        )
                    masked = mask_ignored_regions(img_bgr, gt.ignored_regions)
                    cv2.imwrite(str(dst_img), masked)
                else:
                    _place_image(img_path, dst_img, link_mode=link_mode)

                dst_lbl.write_text("\n".join(yolo_lines), encoding="utf-8")

    # Compute repeat-factor oversampling manifest for train split
    train_repeats, class_repeat_map = compute_repeat_factors(
        train_frame_class_sets,
        freq_threshold=repeat_threshold,
        max_repeat=max_repeat,
    )
    train_balanced_paths: List[str] = []
    for rel_path, rep in zip(split_frame_paths["train"], train_repeats):
        train_balanced_paths.extend([rel_path] * rep)

    total_seqs = sum(len(splits[s]) for s in ("train", "val", "test"))
    total_frames = sum(len(split_frame_paths[s]) for s in ("train", "val", "test"))

    manifest: Dict[str, object] = {
        "split_mode": split_mode,
        "target_ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "seed": seed,
        "dry_run": dry_run,
        "strides": strides,
        "mask_ignored_train": mask_ignored_train,
        "repeat_factor_config": {
            "freq_threshold": repeat_threshold,
            "max_repeat": max_repeat,
        },
        "leakage_verified": True,
        "totals": {
            "sequences": total_seqs,
            "exported_frames": total_frames,
            "train_balanced_entries": len(train_balanced_paths),
        },
        "splits": {
            s: {
                "num_sequences": len(splits[s]),
                "sequence_share": round(len(splits[s]) / total_seqs, 4) if total_seqs else 0.0,
                "num_frames": len(split_frame_paths[s]),
                "frame_share": round(len(split_frame_paths[s]) / total_frames, 4) if total_frames else 0.0,
                "masked_frames": split_masked_frames[s],
                "total_boxes": sum(split_class_counts[s].values()),
                "sequences": [e.seq_name for e in splits[s]],
                "class_counts": split_class_counts[s],
            }
            for s in ("train", "val", "test")
        },
        "train_class_repeat_factors": {
            VISDRONE_CLASSES[cid]: round(val, 4)
            for cid, val in sorted(class_repeat_map.items())
            if 0 <= cid < len(VISDRONE_CLASSES)
        },
    }

    if not dry_run:
        for split_name in ("train", "val", "test"):
            (output_root / f"{split_name}.txt").write_text(
                "\n".join(split_frame_paths[split_name]) + ("\n" if split_frame_paths[split_name] else ""),
                encoding="utf-8",
            )
        (output_root / "train_balanced.txt").write_text(
            "\n".join(train_balanced_paths) + ("\n" if train_balanced_paths else ""),
            encoding="utf-8",
        )

        manifest_path = output_root / "annotations" / "split_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        csv_path = output_root / "annotations" / "class_distribution.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["class_id", "class_name", "train_boxes", "val_boxes", "test_boxes", "total_boxes"],
            )
            writer.writeheader()
            for cid, cname in enumerate(VISDRONE_CLASSES):
                tr_c = split_class_counts["train"][cname]
                va_c = split_class_counts["val"][cname]
                te_c = split_class_counts["test"][cname]
                writer.writerow(
                    {
                        "class_id": cid,
                        "class_name": cname,
                        "train_boxes": tr_c,
                        "val_boxes": va_c,
                        "test_boxes": te_c,
                        "total_boxes": tr_c + va_c + te_c,
                    }
                )

    return manifest
