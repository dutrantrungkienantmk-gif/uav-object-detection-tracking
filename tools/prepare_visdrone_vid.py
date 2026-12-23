"""CLI to prepare VisDrone-VID raw sequences into YOLO train/val/test format.

Default mode follows the official VisDrone2019-VID sequence-level split:
    56 Train / 7 Val / 17 Test-dev (~70.0% / 8.8% / 21.2%)

Examples:
    # Preview splits & stats on currently downloaded raw sequences (writes nothing)
    python tools/prepare_visdrone_vid.py --dry-run

    # Build processed YOLO dataset with stride=4 on train and masked ignored regions
    python tools/prepare_visdrone_vid.py --train-stride 4

    # Custom sequence-level 70/10/20 split across all locally available sequences
    python tools/prepare_visdrone_vid.py --split-mode ratio --ratios 0.70 0.10 0.20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from uav_vod.datasets.prepare_yolo import prepare_visdrone_vid_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert VisDrone-VID sequences into YOLO train/val/test splits without sequence leakage."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/visdrone_vid"),
        help="Directory containing VisDrone2019-VID-{train,val,test-dev}",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/visdrone_vid"),
        help="Destination root for processed YOLO images, labels, and manifests",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        choices=("official", "ratio"),
        default="official",
        help="official: keep VisDrone2019-VID train/val/test-dev (56/7/17); ratio: sequence-level split",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.70, 0.10, 0.20),
        metavar=("TRAIN", "VAL", "TEST"),
        help="Target train/val/test sequence ratios used when --split-mode ratio",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --split-mode ratio")
    parser.add_argument(
        "--train-stride",
        type=int,
        default=4,
        help="Frame sampling stride on train split (e.g., 4 keeps 1 in every 4 frames)",
    )
    parser.add_argument(
        "--val-stride",
        type=int,
        default=1,
        help="Frame sampling stride on val split (keep 1 for full video evaluation)",
    )
    parser.add_argument(
        "--test-stride",
        type=int,
        default=1,
        help="Frame sampling stride on test split (keep 1 for full video evaluation)",
    )
    parser.add_argument(
        "--no-mask-ignored-train",
        action="store_true",
        help="Disable neutral-gray masking of VisDrone ignored_regions on train frames",
    )
    parser.add_argument(
        "--repeat-threshold",
        type=float,
        default=0.05,
        help="Class frame-frequency threshold for rare-class repeat-factor oversampling",
    )
    parser.add_argument(
        "--max-repeat",
        type=int,
        default=3,
        help="Maximum repeat factor per train frame in train_balanced.txt",
    )
    parser.add_argument(
        "--min-box-px",
        type=float,
        default=2.0,
        help="Drop degenerate GT boxes narrower or shorter than this pixel threshold",
    )
    parser.add_argument(
        "--link-mode",
        type=str,
        choices=("hardlink", "copy"),
        default="hardlink",
        help="How unmodified frames are placed in output_root (hardlink falls back to copy)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect discovered sequences and print split statistics without writing files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare_visdrone_vid_dataset(
        raw_root=args.raw_root,
        output_root=args.output_root,
        split_mode=args.split_mode,
        ratios=tuple(args.ratios),
        seed=args.seed,
        train_stride=args.train_stride,
        val_stride=args.val_stride,
        test_stride=args.test_stride,
        mask_ignored_train=not args.no_mask_ignored_train,
        repeat_threshold=args.repeat_threshold,
        max_repeat=args.max_repeat,
        min_box_px=args.min_box_px,
        link_mode=args.link_mode,
        dry_run=args.dry_run,
    )

    mode_tag = "DRY-RUN" if args.dry_run else "EXPORTED"
    totals = manifest["totals"]
    print(f"\n=== VISDRONE-VID PREPARE ({mode_tag}, split_mode={args.split_mode}) ===")
    print(
        f"Total sequences: {totals['sequences']} | Exported frames: {totals['exported_frames']} | "
        f"Train balanced entries: {totals['train_balanced_entries']}"
    )
    for split_name in ("train", "val", "test"):
        info = manifest["splits"][split_name]
        print(
            f"  [{split_name:5s}] seqs={info['num_sequences']:2d} ({info['sequence_share']*100:5.1f}%) | "
            f"frames={info['num_frames']:5d} ({info['frame_share']*100:5.1f}%) | "
            f"boxes={info['total_boxes']:7d} | masked_frames={info['masked_frames']}"
        )
    if manifest["train_class_repeat_factors"]:
        print(f"Train repeat factors: {manifest['train_class_repeat_factors']}")
    if not args.dry_run:
        print(f"Saved manifest -> {args.output_root / 'annotations' / 'split_manifest.json'}")
        print(f"Saved class CSV -> {args.output_root / 'annotations' / 'class_distribution.csv'}")


if __name__ == "__main__":
    main()
