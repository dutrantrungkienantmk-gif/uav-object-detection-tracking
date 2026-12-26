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
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/visdrone_vid"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/visdrone_vid"))
    parser.add_argument("--split-mode", type=str, choices=("official", "ratio"), default="official")
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.70, 0.10, 0.20),
        metavar=("TRAIN", "VAL", "TEST"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--val-stride", type=int, default=1)
    parser.add_argument("--test-stride", type=int, default=1)
    parser.add_argument("--no-mask-ignored-train", action="store_true")
    parser.add_argument("--repeat-threshold", type=float, default=0.05)
    parser.add_argument("--max-repeat", type=int, default=3)
    parser.add_argument("--min-box-px", type=float, default=2.0)
    parser.add_argument("--link-mode", type=str, choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--dry-run", action="store_true")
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
