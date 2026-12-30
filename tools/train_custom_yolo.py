from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import yaml
from ultralytics import YOLO


def _read_label_classes(label_path: Path) -> List[int]:
    if not label_path.exists():
        return []
    classes: List[int] = []
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            classes.append(int(ln.split()[0]))
    return classes


def _collect_labeled_images(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            pairs.append((img_path.resolve(), lbl_path.resolve()))
    return pairs


def _build_bootstrap_split(
    pairs: Sequence[Tuple[Path, Path]],
    val_blocks: Sequence[Sequence[int]],
    buffer_frames: int,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[int]]:
    n = len(pairs)
    val_set = set()
    buf_set = set()
    for start, end in val_blocks:
        s = max(0, int(start))
        e = min(n - 1, int(end))
        for i in range(s, e + 1):
            val_set.add(i)
        for i in range(max(0, s - buffer_frames), s):
            buf_set.add(i)
        for i in range(e + 1, min(n, e + 1 + buffer_frames)):
            buf_set.add(i)
    buf_set -= val_set

    train_pairs: List[Tuple[Path, Path]] = []
    val_pairs: List[Tuple[Path, Path]] = []
    for idx, pair in enumerate(pairs):
        if idx in val_set:
            val_pairs.append(pair)
        elif idx not in buf_set:
            train_pairs.append(pair)
    return train_pairs, val_pairs, sorted(buf_set)


def _apply_rare_class_oversampling(
    train_pairs: Sequence[Tuple[Path, Path]],
    repeat_threshold: float,
    max_repeat: int,
    class_repeat_overrides: Dict[int, int] | None = None,
) -> Tuple[List[Path], Dict[int, int], Dict[int, float]]:
    n = len(train_pairs)
    if n == 0:
        return [], {}, {}

    overrides = {int(k): int(v) for k, v in (class_repeat_overrides or {}).items()}
    img_classes: List[set[int]] = []
    cls_img_freq: Counter = Counter()
    for _, lbl_path in train_pairs:
        cset = set(_read_label_classes(lbl_path))
        img_classes.append(cset)
        for cid in cset:
            cls_img_freq[cid] += 1

    cls_rf: Dict[int, float] = {}
    for cid, cnt in cls_img_freq.items():
        if cid in overrides:
            cls_rf[cid] = float(max(1, min(int(max_repeat), overrides[cid])))
        else:
            frac = cnt / float(n)
            rf = math.sqrt(repeat_threshold / frac) if frac < repeat_threshold else 1.0
            cls_rf[cid] = min(float(max_repeat), rf)

    expanded: List[Path] = []
    repeat_hist: Counter = Counter()
    for (img_path, _), cset in zip(train_pairs, img_classes):
        rf = max((cls_rf[c] for c in cset), default=1.0)
        reps = max(1, min(int(max_repeat), int(math.ceil(rf))))
        repeat_hist[reps] += 1
        for _ in range(reps):
            expanded.append(img_path)

    return expanded, dict(repeat_hist), {k: round(v, 3) for k, v in sorted(cls_rf.items())}


def _count_boxes_by_class(pairs: Sequence[Tuple[Path, Path]], names: Dict[int, str]) -> Dict[str, int]:
    cnt: Counter = Counter()
    for _, lp in pairs:
        for cid in _read_label_classes(lp):
            cnt[cid] += 1
    return {names[cid]: int(cnt.get(cid, 0)) for cid in sorted(names.keys())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 on visdrone_custom 6-class dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_visdrone_custom.yaml"))
    parser.add_argument(
        "--mode",
        type=str,
        default="bootstrap",
        choices=["bootstrap", "official"],
        help="bootstrap: internal split inside train/ for v1; official: use separate train/ and val/ folders.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override base weights path")
    parser.add_argument("--imgsz", type=int, default=None, help="Override training image size")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers")
    parser.add_argument("--name", type=str, default=None, help="Override run folder name under weights/finetuned/")
    parser.add_argument("--split-tag", type=str, default=None, help="Optional split file prefix under train_splits/")
    parser.add_argument("--no-oversample", action="store_true", help="Disable rare-class oversampling")
    parser.add_argument("--render-demo-video", type=Path, default=None, help="Optional video path to auto-render stage demo mp4 using best.pt after training")
    parser.add_argument("--demo-video-name", type=str, default=None, help="Optional stage demo video filename (e.g. train_v3_demo.mp4)")
    parser.add_argument("--dry-run", action="store_true", help="Prepare split/YAML files only without starting training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_cfg_path = Path(cfg["dataset"]["config"])
    ds_root = Path(cfg["dataset"]["root"]).resolve()
    ds_cfg = yaml.safe_load(ds_cfg_path.read_text(encoding="utf-8"))
    names: Dict[int, str] = {int(k): str(v) for k, v in ds_cfg["names"].items()}

    train_all = _collect_labeled_images(ds_root / "train" / "images", ds_root / "train" / "labels")
    if not train_all:
        raise RuntimeError(f"No labeled images found in {ds_root / 'train'}. Run tools/export_cvat_to_yolo.py first.")

    splits_dir = ds_root / "train_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    per_split_summary: Dict[str, Dict[str, int]] = {}
    extra_val_lists: Dict[str, List[Path]] = {}
    if args.mode == "bootstrap":
        bcfg = cfg["bootstrap_split"]
        buf_n = int(bcfg.get("buffer_frames", 3))
        source_splits = bcfg.get("source_splits")
        if source_splits:
            train_pairs = []
            val_pairs = []
            buf_indices = []
            for sp_name, sp_blocks in source_splits.items():
                sp_all = _collect_labeled_images(ds_root / sp_name / "images", ds_root / sp_name / "labels")
                if not sp_all:
                    raise RuntimeError(f"No labeled images found in {ds_root / sp_name}. Run export_cvat_to_yolo.py first.")
                sp_tr, sp_val, sp_buf = _build_bootstrap_split(
                    sp_all,
                    val_blocks=sp_blocks or [],
                    buffer_frames=buf_n,
                )
                train_pairs.extend(sp_tr)
                val_pairs.extend(sp_val)
                buf_indices.extend(sp_buf)
                per_split_summary[sp_name] = {
                    "total": len(sp_all),
                    "train": len(sp_tr),
                    "val": len(sp_val),
                    "buffer": len(sp_buf),
                }
                if sp_val:
                    extra_val_lists[sp_name] = [p[0] for p in sp_val]
        else:
            train_pairs, val_pairs, buf_indices = _build_bootstrap_split(
                train_all,
                val_blocks=bcfg["val_blocks"],
                buffer_frames=buf_n,
            )
            per_split_summary["train"] = {
                "total": len(train_all),
                "train": len(train_pairs),
                "val": len(val_pairs),
                "buffer": len(buf_indices),
            }
        split_tag = args.split_tag or str(bcfg.get("split_tag", "bootstrap_v1"))
    else:
        train_pairs = list(train_all)
        val_pairs = _collect_labeled_images(ds_root / "val" / "images", ds_root / "val" / "labels")
        buf_indices = []
        if not val_pairs:
            raise RuntimeError(
                f"Official mode requires labeled validation images in {ds_root / 'val' / 'labels'}. "
                "Use --mode bootstrap while building v1 on train only."
            )
        split_tag = args.split_tag or "official"

    ocfg = cfg.get("oversampling", {})
    use_oversample = bool(ocfg.get("enabled", True)) and not args.no_oversample
    if use_oversample:
        train_list, repeat_hist, cls_rf = _apply_rare_class_oversampling(
            train_pairs,
            repeat_threshold=float(ocfg.get("repeat_threshold", 0.25)),
            max_repeat=int(ocfg.get("max_repeat", 3)),
            class_repeat_overrides=ocfg.get("class_repeat_overrides"),
        )
    else:
        train_list = [p[0] for p in train_pairs]
        repeat_hist = {1: len(train_pairs)}
        cls_rf = {}

    val_list = [p[0] for p in val_pairs]
    train_txt = splits_dir / f"{split_tag}_train.txt"
    val_txt = splits_dir / f"{split_tag}_val.txt"
    data_yaml = splits_dir / f"{split_tag}_data.yaml"

    train_txt.write_text("\n".join(str(p).replace("\\", "/") for p in train_list) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(str(p).replace("\\", "/") for p in val_list) + "\n", encoding="utf-8")
    extra_val_paths: Dict[str, str] = {}
    for sp_name, sp_val_list in extra_val_lists.items():
        sp_val_txt = splits_dir / f"{split_tag}_val_{sp_name}.txt"
        sp_val_txt.write_text("\n".join(str(p).replace("\\", "/") for p in sp_val_list) + "\n", encoding="utf-8")
        extra_val_paths[sp_name] = str(sp_val_txt)

    yaml_payload = {
        "path": str(ds_root).replace("\\", "/"),
        "train": str(train_txt.resolve()).replace("\\", "/"),
        "val": str(val_txt.resolve()).replace("\\", "/"),
        "nc": len(names),
        "names": names,
    }
    data_yaml.write_text(yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    train_cls_counts = _count_boxes_by_class(train_pairs, names)
    val_cls_counts = _count_boxes_by_class(val_pairs, names)

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": args.mode,
        "per_split_summary": per_split_summary,
        "train_unique_images": len(train_pairs),
        "train_balanced_entries": len(train_list),
        "val_images": len(val_pairs),
        "extra_val_lists": extra_val_paths,
        "buffer_excluded_count": len(buf_indices),
        "oversampling_enabled": use_oversample,
        "repeat_histogram": repeat_hist,
        "class_repeat_factors": cls_rf,
        "train_boxes_per_class": train_cls_counts,
        "val_boxes_per_class": val_cls_counts,
        "data_yaml": str(data_yaml),
        "note": (
            "Internal bootstrap split for v1 model building & Active Learning only; "
            "do NOT report bootstrap val metrics as leakage-free final evaluation."
            if args.mode == "bootstrap"
            else "Official separate train/val split."
        ),
    }
    manifest_path = splits_dir / f"{split_tag}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Training Split Prepared ===")
    print(f"Mode                : {args.mode}")
    print(f"Train unique images : {len(train_pairs)} -> balanced entries: {len(train_list)} (repeat hist: {repeat_hist})")
    print(f"Val images          : {len(val_pairs)} (buffer excluded: {len(buf_indices)})")
    print(f"Train boxes / class : {train_cls_counts}")
    print(f"Val boxes / class   : {val_cls_counts}")
    print(f"Data YAML           : {data_yaml}")

    tcfg = dict(cfg["train"])
    if args.model is not None:
        tcfg["model"] = args.model
    if args.imgsz is not None:
        tcfg["imgsz"] = args.imgsz
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    if args.batch is not None:
        tcfg["batch"] = args.batch
    if args.workers is not None:
        tcfg["workers"] = args.workers
    if args.name is not None:
        tcfg["name"] = args.name

    device = 0 if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(f"CUDA GPU            : {torch.cuda.get_device_name(0)} (free {free_b / 1024**2:.0f} / {total_b / 1024**2:.0f} MiB)")
    else:
        print("CUDA GPU            : unavailable (running on CPU)")

    if args.dry_run:
        print("Dry-run complete (training skipped).")
        return

    model_path = str(tcfg.pop("model"))
    tcfg["data"] = str(data_yaml.resolve())
    tcfg["project"] = str(Path(tcfg["project"]).resolve())
    tcfg["device"] = device

    print(f"Starting YOLO training: model={model_path}, imgsz={tcfg['imgsz']}, batch={tcfg['batch']}, epochs={tcfg['epochs']}")
    model = YOLO(model_path)
    results = model.train(**tcfg)

    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else Path(tcfg["project"]) / str(tcfg["name"])
    print(f"Training finished. Save dir: {save_dir}")
    best_pt = save_dir / "weights" / "best.pt"
    if best_pt.exists():
        print(f"Best weights saved at: {best_pt}")
        if args.render_demo_video is not None:
            vid_name = args.demo_video_name or f"train_{save_dir.name}_demo.mp4"
            demo_dir = Path("outputs") / "train" / f"{save_dir.name}_demo"
            demo_cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "run_video_inference.py"),
                "--video",
                str(args.render_demo_video),
                "--weights",
                str(best_pt),
                "--run-label",
                save_dir.name,
                "--output-dir",
                str(demo_dir),
                "--imgsz",
                str(tcfg["imgsz"]),
                "--half",
                "--save-video",
                "--video-name",
                vid_name,
                "--sample-interval-sec",
                "25",
            ]
            print(f"Auto-rendering demo video: {' '.join(demo_cmd)}")
            subprocess.run(demo_cmd, check=True)


if __name__ == "__main__":
    main()
