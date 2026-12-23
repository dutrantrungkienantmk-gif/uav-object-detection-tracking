"""Parser and data structures for VisDrone-VID sequences and GT annotations.

VisDrone-VID annotation line format (1-indexed frames):
    <frame_index>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,
    <score>,<object_category>,<truncation>,<occlusion>

Category IDs in raw VisDrone-VID files:
    0: ignored regions
    1..10: evaluated classes (mapped to 0..9 to match YOLO class indices)
    11: others (ignored during standard 10-class VisDrone evaluation)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

VISDRONE_CLASSES: List[str] = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


@dataclass
class FrameGroundTruth:
    """Ground truth annotations for a single VisDrone-VID video frame."""

    frame_id: int
    boxes: np.ndarray           # (M, 4) float32 in [x1, y1, x2, y2]
    classes: np.ndarray         # (M,) int64 in 0..9
    track_ids: np.ndarray       # (M,) int64
    truncations: np.ndarray     # (M,) int64
    occlusions: np.ndarray      # (M,) int64
    ignored_regions: np.ndarray # (R, 4) float32 in [x1, y1, x2, y2]

    @property
    def cardinality(self) -> int:
        """GT Object Cardinality: total number of valid target instances."""
        return int(len(self.boxes))


def empty_frame_gt(frame_id: int) -> FrameGroundTruth:
    """Return an empty FrameGroundTruth container for frames with no objects."""
    return FrameGroundTruth(
        frame_id=frame_id,
        boxes=np.zeros((0, 4), dtype=np.float32),
        classes=np.zeros((0,), dtype=np.int64),
        track_ids=np.zeros((0,), dtype=np.int64),
        truncations=np.zeros((0,), dtype=np.int64),
        occlusions=np.zeros((0,), dtype=np.int64),
        ignored_regions=np.zeros((0, 4), dtype=np.float32),
    )


def load_visdrone_vid_annotations(ann_path: Path | str) -> Dict[int, FrameGroundTruth]:
    """Load a VisDrone-VID sequence annotation `.txt` file grouped by 1-based frame_id."""
    ann_path = Path(ann_path)
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    per_frame_valid: Dict[int, List[tuple]] = {}
    per_frame_ignored: Dict[int, List[List[float]]] = {}
    all_frame_ids = set()

    with ann_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p for p in line.split(",") if p != ""]
            if len(parts) < 10:
                continue
            frame_id = int(parts[0])
            target_id = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            score = int(parts[6])
            cat = int(parts[7])
            trunc = int(parts[8])
            occ = int(parts[9])

            if w <= 0 or h <= 0:
                continue

            all_frame_ids.add(frame_id)
            x2, y2 = x + w, y + h

            # Official VisDrone protocol: cat 0 (ignored regions), cat 11 (others), or score 0
            if cat == 0 or cat == 11 or score == 0:
                per_frame_ignored.setdefault(frame_id, []).append([x, y, x2, y2])
            elif 1 <= cat <= 10:
                per_frame_valid.setdefault(frame_id, []).append(
                    (x, y, x2, y2, cat - 1, target_id, trunc, occ)
                )

    result: Dict[int, FrameGroundTruth] = {}
    for fid in sorted(all_frame_ids):
        valid = per_frame_valid.get(fid, [])
        ignored = per_frame_ignored.get(fid, [])
        if valid:
            arr = np.array(valid, dtype=np.float64)
            boxes = arr[:, 0:4].astype(np.float32)
            classes = arr[:, 4].astype(np.int64)
            track_ids = arr[:, 5].astype(np.int64)
            truncations = arr[:, 6].astype(np.int64)
            occlusions = arr[:, 7].astype(np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            classes = np.zeros((0,), dtype=np.int64)
            track_ids = np.zeros((0,), dtype=np.int64)
            truncations = np.zeros((0,), dtype=np.int64)
            occlusions = np.zeros((0,), dtype=np.int64)

        ign_arr = (
            np.array(ignored, dtype=np.float32)
            if ignored
            else np.zeros((0, 4), dtype=np.float32)
        )
        result[fid] = FrameGroundTruth(
            frame_id=fid,
            boxes=boxes,
            classes=classes,
            track_ids=track_ids,
            truncations=truncations,
            occlusions=occlusions,
            ignored_regions=ign_arr,
        )
    return result


def list_sequence_frames(seq_dir: Path | str) -> List[tuple[int, Path]]:
    """Return sorted `(frame_id, image_path)` pairs for a VisDrone-VID sequence folder."""
    seq_dir = Path(seq_dir)
    if not seq_dir.is_dir():
        raise FileNotFoundError(f"Sequence directory not found: {seq_dir}")

    frames: List[tuple[int, Path]] = []
    for img_path in sorted(seq_dir.glob("*.jpg")):
        try:
            fid = int(img_path.stem)
        except ValueError:
            continue
        frames.append((fid, img_path))
    frames.sort(key=lambda item: item[0])
    return frames
