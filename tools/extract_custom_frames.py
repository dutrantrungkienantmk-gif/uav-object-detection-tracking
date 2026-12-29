from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import yaml


def assign_split(
    timestamp_s: float,
    train_end: float,
    val_start: float,
    val_end: float,
    test_start: float,
) -> Optional[str]:
    if timestamp_s <= train_end + 1e-6:
        return "train"
    if val_start - 1e-6 <= timestamp_s <= val_end + 1e-6:
        return "val"
    if timestamp_s >= test_start - 1e-6:
        return "test"
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract clean frames from custom UAV video into YOLO splits.")
    parser.add_argument("--video", type=Path, default=Path("data/raw/custom_videos/train/visdrone_custom.mp4"))
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/visdrone_custom.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/visdrone_custom"))
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test", "time_split"],
        help="Target split folder for the whole video (default: train). Use time_split only for legacy single-video slicing.",
    )
    parser.add_argument("--prefix", type=str, default=None, help="Filename prefix (defaults to video stem when --split != time_split)")
    parser.add_argument("--stride", type=int, default=5, help="Extract 1 frame every N frames")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality (1-100)")
    parser.add_argument("--train-end", type=float, default=132.0, help="Legacy time_split train end in seconds")
    parser.add_argument("--val-start", type=float, default=135.0, help="Legacy time_split val start in seconds")
    parser.add_argument("--val-end", type=float, default=152.0, help="Legacy time_split val end in seconds")
    parser.add_argument("--test-start", type=float, default=155.0, help="Legacy time_split test start in seconds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.split == "time_split" and not (args.train_end < args.val_start < args.val_end < args.test_start):
        raise ValueError("Time split boundaries must satisfy train_end < val_start < val_end < test_start")

    ds_cfg = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    names_map = ds_cfg.get("names", {})
    class_names = [names_map[i] for i in sorted(names_map.keys())]

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    for sp in ("train", "val", "test"):
        (args.output_root / sp / "images").mkdir(parents=True, exist_ok=True)
        (args.output_root / sp / "labels").mkdir(parents=True, exist_ok=True)
        (args.output_root / sp / "gt").mkdir(parents=True, exist_ok=True)

    (args.output_root / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)]
    split_counters: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_exported: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_ranges: Dict[str, Dict[str, Optional[float]]] = {
        s: {"first_frame": None, "last_frame": None, "first_t": None, "last_t": None}
        for s in ("train", "val", "test")
    }
    buffer_skipped = 0
    rows: List[dict] = []
    file_prefix = args.prefix if args.prefix is not None else (
        "frame" if args.split == "time_split" else args.video.stem
    )

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        t_s = (frame_idx - 1) / fps

        if args.split == "time_split":
            split = assign_split(t_s, args.train_end, args.val_start, args.val_end, args.test_start)
            if split is None:
                buffer_skipped += 1
                continue
        else:
            split = args.split

        local_idx = split_counters[split]
        split_counters[split] += 1

        if local_idx % args.stride != 0:
            continue

        fname = f"{file_prefix}_{frame_idx:04d}.jpg"
        out_path = args.output_root / split / "images" / fname
        ok_write = cv2.imwrite(str(out_path), frame_bgr, encode_params)
        if not ok_write:
            raise RuntimeError(f"Failed to write image: {out_path}")

        split_exported[split] += 1
        rng = split_ranges[split]
        if rng["first_frame"] is None:
            rng["first_frame"] = frame_idx
            rng["first_t"] = round(t_s, 3)
        rng["last_frame"] = frame_idx
        rng["last_t"] = round(t_s, 3)

        rows.append(
            {
                "split": split,
                "filename": fname,
                "frame_id": frame_idx,
                "timestamp_s": round(t_s, 3),
                "relative_image_path": f"{split}/images/{fname}",
                "relative_label_path": f"{split}/labels/{file_prefix}_{frame_idx:04d}.txt",
            }
        )

    cap.release()

    total_exported = sum(split_exported.values())
    index_name = "frames_index.csv" if args.split == "time_split" else f"frames_index_{args.split}_{args.video.stem}.csv"
    manifest_name = "extract_manifest.json" if args.split == "time_split" else f"extract_manifest_{args.split}_{args.video.stem}.json"

    index_csv = args.output_root / index_name
    if rows:
        with index_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    manifest = {
        "source_video": str(args.video),
        "target_split": args.split,
        "file_prefix": file_prefix,
        "resolution": f"{width}x{height}",
        "video_fps": fps,
        "total_video_frames": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "stride": args.stride,
        "effective_sampling_fps": round(fps / args.stride, 2),
        "jpeg_quality": args.jpeg_quality,
        "classes": class_names,
        "buffer_frames_excluded": buffer_skipped,
        "total_exported_frames": total_exported,
        "splits": {
            s: {
                "raw_frames_in_segment": split_counters[s],
                "exported_frames": split_exported[s],
                "share_pct": round(100.0 * split_exported[s] / max(total_exported, 1), 2),
                **split_ranges[s],
            }
            for s in ("train", "val", "test")
        },
    }

    manifest_path = args.output_root / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== EXTRACTED CLEAN FRAMES (split={args.split}, stride={args.stride}, ~{fps/args.stride:.1f} FPS) ===")
    print(f"Video: {args.video} ({width}x{height}, {frame_idx} frames, {manifest['duration_s']}s)")
    print(f"Buffer frames excluded: {buffer_skipped} | Total exported: {total_exported} images")
    for s in ("train", "val", "test"):
        st = manifest["splits"][s]
        if st["exported_frames"] > 0 or args.split == "time_split":
            print(
                f"  [{s:5s}] {st['exported_frames']:4d} images ({st['share_pct']:5.2f}%) | "
                f"frames {st['first_frame']}..{st['last_frame']} (t={st['first_t']}s..{st['last_t']}s)"
            )
    print(f"Saved manifest -> {manifest_path}")
    print(f"Saved index CSV -> {index_csv}")


if __name__ == "__main__":
    main()
