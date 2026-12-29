from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


CLASS_COLORS_BGR = {
    0: (94, 197, 34),    # person
    1: (212, 182, 6),    # boat
    2: (249, 121, 232),  # motorbike
    3: (248, 189, 56),   # bicycle
    4: (22, 115, 249),   # truck
    5: (68, 68, 239),    # car
}


def _cvat_request(base_url: str, path: str, auth_header: str) -> dict:
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, headers={"Authorization": auth_header}, method="GET")
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def _interpolate_track_boxes(
    track: dict,
    start_frame: int,
    stop_frame: int,
) -> Dict[int, Tuple[List[float], bool]]:
    """Interpolate CVAT track rectangles across [start_frame, stop_frame], respecting `outside`."""
    shapes = sorted(track.get("shapes", []), key=lambda s: int(s["frame"]))
    if not shapes:
        return {}

    out: Dict[int, Tuple[List[float], bool]] = {}
    first_f = max(start_frame, int(shapes[0]["frame"]))
    idx = 0
    n = len(shapes)

    for f in range(first_f, stop_frame + 1):
        while idx + 1 < n and int(shapes[idx + 1]["frame"]) <= f:
            idx += 1
        cur = shapes[idx]
        cur_f = int(cur["frame"])

        if cur_f == f:
            if not cur.get("outside", False):
                out[f] = ([float(v) for v in cur["points"][:4]], bool(cur.get("occluded", False)))
            continue

        if cur.get("outside", False):
            continue

        if idx + 1 < n:
            nxt = shapes[idx + 1]
            nxt_f = int(nxt["frame"])
            if nxt_f > cur_f:
                t = (f - cur_f) / float(nxt_f - cur_f)
                pts = [
                    float(cur["points"][k]) + t * (float(nxt["points"][k]) - float(cur["points"][k]))
                    for k in range(4)
                ]
                out[f] = (pts, bool(cur.get("occluded", False)))
                continue

        out[f] = ([float(v) for v in cur["points"][:4]], bool(cur.get("occluded", False)))

    return out


def _clamp_box(
    pts: List[float],
    width: int,
    height: int,
    min_box_px: float,
) -> Tuple[Optional[Tuple[float, float, float, float]], bool]:
    x1, y1, x2, y2 = float(pts[0]), float(pts[1]), float(pts[2]), float(pts[3])
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    cx1 = max(0.0, min(float(width), x1))
    cy1 = max(0.0, min(float(height), y1))
    cx2 = max(0.0, min(float(width), x2))
    cy2 = max(0.0, min(float(height), y2))
    was_clamped = (cx1 != x1) or (cy1 != y1) or (cx2 != x2) or (cy2 != y2)

    if (cx2 - cx1) < min_box_px or (cy2 - cy1) < min_box_px:
        return None, was_clamped
    return (cx1, cy1, cx2, cy2), was_clamped


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _scale_bucket(w: float, h: float) -> str:
    area = w * h
    if area < 32.0 * 32.0:
        return "small_lt32"
    if area < 96.0 * 96.0:
        return "medium_32_96"
    return "large_ge96"


def _render_yolo_qa_preview(
    img_path: Path,
    label_path: Path,
    names: Dict[int, str],
    out_path: Path,
    title: str,
) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        cid = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        x1 = int(round((cx - bw * 0.5) * w))
        y1 = int(round((cy - bh * 0.5) * h))
        x2 = int(round((cx + bw * 0.5) * w))
        y2 = int(round((cy + bh * 0.5) * h))
        col = CLASS_COLORS_BGR.get(cid, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(
            img,
            names.get(cid, str(cid)),
            (max(0, x1), max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            col,
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(img, (0, 0), (w, 34), (15, 15, 20), -1)
    cv2.putText(
        img,
        f"{title} | {img_path.name} | YOLO boxes: {len(lines)}",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backup CVAT tasks and export interpolated annotations to YOLO + MOT formats."
    )
    parser.add_argument("--cvat-url", type=str, default="http://localhost:8080")
    parser.add_argument("--username", type=str, default=os.environ.get("CVAT_USERNAME", "admin"))
    parser.add_argument("--password", type=str, default=os.environ.get("CVAT_PASSWORD", ""))
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/visdrone_custom.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/visdrone_custom"))
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        choices=["train", "val", "test"],
        help="Splits to export into <split>/labels/ and <split>/gt/gt.txt (default: train only).",
    )
    parser.add_argument("--no-backup", action="store_true", help="Skip full JSON backup of all CVAT tasks")
    parser.add_argument("--min-box-px", type=float, default=2.0, help="Drop clamped boxes smaller than this side (px)")
    parser.add_argument("--dup-iou", type=float, default=0.85, help="Flag same-class box pairs with IoU >= threshold")
    parser.add_argument("--qa-previews", type=int, default=4, help="Number of visual QA preview JPGs per exported split")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.password:
        raise ValueError("CVAT password is required via --password or CVAT_PASSWORD environment variable.")

    token = base64.b64encode(f"{args.username}:{args.password}".encode("ascii")).decode("ascii")
    auth_header = f"Basic {token}"

    ds_cfg = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    id_to_name: Dict[int, str] = {int(k): str(v) for k, v in ds_cfg["names"].items()}
    name_to_id: Dict[str, int] = {v: k for k, v in id_to_name.items()}

    tasks = _cvat_request(args.cvat_url, "/api/tasks?page_size=100", auth_header).get("results", [])
    tasks_by_name = {str(t["name"]).lower(): t for t in tasks}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir: Optional[Path] = None
    if not args.no_backup:
        backup_dir = args.output_root / "cvat_backups" / f"snapshot_{timestamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)

    backup_manifest: List[dict] = []
    cached_task_data: Dict[str, dict] = {}

    for split_name in ("train", "val", "test"):
        task = tasks_by_name.get(split_name)
        if task is None:
            continue
        tid = int(task["id"])
        meta = _cvat_request(args.cvat_url, f"/api/tasks/{tid}/data/meta", auth_header)
        labels_list = _cvat_request(args.cvat_url, f"/api/labels?task_id={tid}&page_size=100", auth_header).get(
            "results", []
        )
        jobs = sorted(
            _cvat_request(args.cvat_url, f"/api/jobs?task_id={tid}&page_size=100", auth_header).get("results", []),
            key=lambda j: int(j["start_frame"]),
        )
        job_anns: Dict[int, dict] = {}
        for j in jobs:
            jid = int(j["id"])
            ann = _cvat_request(args.cvat_url, f"/api/jobs/{jid}/annotations", auth_header)
            job_anns[jid] = ann
            if backup_dir is not None:
                (backup_dir / f"task_{tid}_{split_name}_job_{jid}.json").write_text(
                    json.dumps(ann, indent=2), encoding="utf-8"
                )
            backup_manifest.append(
                {
                    "task_id": tid,
                    "split": split_name,
                    "job_id": jid,
                    "start_frame": int(j["start_frame"]),
                    "stop_frame": int(j["stop_frame"]),
                    "state": j.get("state"),
                    "updated_date": j.get("updated_date"),
                    "track_count": len(ann.get("tracks", [])),
                    "shape_count": len(ann.get("shapes", [])),
                    "track_sources": dict(Counter(t.get("source", "unknown") for t in ann.get("tracks", []))),
                    "shape_sources": dict(Counter(s.get("source", "unknown") for s in ann.get("shapes", []))),
                }
            )
        cached_task_data[split_name] = {
            "task": task,
            "meta": meta,
            "labels": {int(l["id"]): str(l["name"]) for l in labels_list},
            "jobs": jobs,
            "job_anns": job_anns,
        }

    if backup_dir is not None:
        (backup_dir / "manifest.json").write_text(json.dumps(backup_manifest, indent=2), encoding="utf-8")

    summary: dict = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_config": str(args.dataset_config),
        "classes": id_to_name,
        "backup_dir": str(backup_dir) if backup_dir is not None else None,
        "exported_splits": list(args.splits),
        "unexported_cvat_tasks": {},
        "splits": {},
    }

    for split_name, tdata in cached_task_data.items():
        if split_name not in args.splits:
            jobs_info = [m for m in backup_manifest if m["split"] == split_name]
            summary["unexported_cvat_tasks"][split_name] = {
                "task_id": int(tdata["task"]["id"]),
                "frame_count": len(tdata["meta"].get("frames", [])),
                "jobs": jobs_info,
                "reason": "Not included in --splits (kept unexported until verified/split cleanly).",
            }

    csv_rows: List[dict] = []

    for split_name in args.splits:
        if split_name not in cached_task_data:
            raise RuntimeError(f"CVAT task for split '{split_name}' was not found.")
        tdata = cached_task_data[split_name]
        frames_meta = tdata["meta"].get("frames", [])
        cvat_labels = tdata["labels"]
        jobs = tdata["jobs"]
        job_anns = tdata["job_anns"]

        split_dir = args.output_root / split_name
        labels_dir = split_dir / "labels"
        gt_dir = split_dir / "gt"
        labels_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        # Clean stale .txt files before writing fresh export
        for old_txt in labels_dir.glob("*.txt"):
            old_txt.unlink()

        frame_boxes: Dict[int, List[dict]] = defaultdict(list)
        frame_ignores: Dict[int, List[dict]] = defaultdict(list)

        clamped_count = 0
        dropped_small_count = 0
        unknown_label_count = 0
        class_counts: Counter = Counter()
        scale_counts: Counter = Counter()
        source_counts: Counter = Counter()
        per_class_scale: Dict[str, Counter] = defaultdict(Counter)
        per_class_source: Dict[str, Counter] = defaultdict(Counter)
        per_job_stats: List[dict] = []

        next_mot_tid = 1
        for j in jobs:
            jid = int(j["id"])
            start_f = int(j["start_frame"])
            stop_f = int(j["stop_frame"])
            ann = job_anns[jid]
            j_boxes = 0
            j_ignores = 0
            j_sources = Counter()

            for tr in ann.get("tracks", []):
                lname = cvat_labels.get(int(tr["label_id"]), "")
                src = str(tr.get("source", "unknown"))
                interp = _interpolate_track_boxes(tr, start_f, stop_f)
                mot_tid = next_mot_tid
                next_mot_tid += 1
                for f, (pts, occluded) in interp.items():
                    if not (0 <= f < len(frames_meta)):
                        continue
                    fw = int(frames_meta[f]["width"])
                    fh = int(frames_meta[f]["height"])
                    clamped, was_clamped = _clamp_box(pts, fw, fh, args.min_box_px)
                    if was_clamped:
                        clamped_count += 1
                    if clamped is None:
                        dropped_small_count += 1
                        continue
                    if lname in ("ignore", "other"):
                        frame_ignores[f].append(
                            {"bbox_xyxy": [round(v, 2) for v in clamped], "label": lname, "source": src}
                        )
                        j_ignores += 1
                        continue
                    if lname not in name_to_id:
                        unknown_label_count += 1
                        continue
                    cid = name_to_id[lname]
                    bw = clamped[2] - clamped[0]
                    bh = clamped[3] - clamped[1]
                    sb = _scale_bucket(bw, bh)
                    frame_boxes[f].append(
                        {
                            "class_id": cid,
                            "class_name": lname,
                            "bbox_xyxy": clamped,
                            "track_id": mot_tid,
                            "cvat_track_id": int(tr["id"]),
                            "occluded": occluded,
                            "source": src,
                        }
                    )
                    class_counts[lname] += 1
                    scale_counts[sb] += 1
                    source_counts[src] += 1
                    per_class_scale[lname][sb] += 1
                    per_class_source[lname][src] += 1
                    j_boxes += 1
                    j_sources[src] += 1

            for sh in ann.get("shapes", []):
                if sh.get("type") != "rectangle" or sh.get("outside", False):
                    continue
                f = int(sh["frame"])
                if not (start_f <= f <= stop_f) or not (0 <= f < len(frames_meta)):
                    continue
                lname = cvat_labels.get(int(sh["label_id"]), "")
                src = str(sh.get("source", "unknown"))
                fw = int(frames_meta[f]["width"])
                fh = int(frames_meta[f]["height"])
                clamped, was_clamped = _clamp_box(sh["points"][:4], fw, fh, args.min_box_px)
                if was_clamped:
                    clamped_count += 1
                if clamped is None:
                    dropped_small_count += 1
                    continue
                if lname in ("ignore", "other"):
                    frame_ignores[f].append(
                        {"bbox_xyxy": [round(v, 2) for v in clamped], "label": lname, "source": src}
                    )
                    j_ignores += 1
                    continue
                if lname not in name_to_id:
                    unknown_label_count += 1
                    continue
                cid = name_to_id[lname]
                bw = clamped[2] - clamped[0]
                bh = clamped[3] - clamped[1]
                sb = _scale_bucket(bw, bh)
                frame_boxes[f].append(
                    {
                        "class_id": cid,
                        "class_name": lname,
                        "bbox_xyxy": clamped,
                        "track_id": -1,
                        "cvat_track_id": -1,
                        "occluded": bool(sh.get("occluded", False)),
                        "source": src,
                    }
                )
                class_counts[lname] += 1
                scale_counts[sb] += 1
                source_counts[src] += 1
                per_class_scale[lname][sb] += 1
                per_class_source[lname][src] += 1
                j_boxes += 1
                j_sources[src] += 1

            per_job_stats.append(
                {
                    "job_id": jid,
                    "start_frame": start_f,
                    "stop_frame": stop_f,
                    "frames": stop_f - start_f + 1,
                    "exported_boxes": j_boxes,
                    "ignore_boxes": j_ignores,
                    "box_sources": dict(j_sources),
                }
            )

        # Write YOLO .txt labels, MOT gt.txt, ignore_regions.json, and check duplicate same-class pairs
        mot_lines: List[str] = []
        ignore_export: Dict[str, List[dict]] = {}
        zero_box_frames: List[str] = []
        missing_images: List[str] = []
        dup_warnings: List[dict] = []

        for f, fmeta in enumerate(frames_meta):
            rel_name = str(fmeta["name"]).replace("\\", "/")
            img_stem = Path(rel_name).stem
            img_path = split_dir / "images" / f"{img_stem}.jpg"
            if not img_path.exists():
                missing_images.append(img_path.name)
            fw = int(fmeta["width"])
            fh = int(fmeta["height"])

            boxes = frame_boxes.get(f, [])
            if not boxes:
                zero_box_frames.append(img_path.name)

            # High-IoU same-class duplicate diagnostic
            for i in range(len(boxes)):
                for k in range(i + 1, len(boxes)):
                    if boxes[i]["class_id"] == boxes[k]["class_id"]:
                        iou = _box_iou(boxes[i]["bbox_xyxy"], boxes[k]["bbox_xyxy"])
                        if iou >= args.dup_iou:
                            dup_warnings.append(
                                {
                                    "frame": f,
                                    "image": img_path.name,
                                    "class": boxes[i]["class_name"],
                                    "iou": round(iou, 3),
                                    "cvat_ids": [boxes[i]["cvat_track_id"], boxes[k]["cvat_track_id"]],
                                }
                            )

            yolo_lines: List[str] = []
            for b in boxes:
                x1, y1, x2, y2 = b["bbox_xyxy"]
                bw = x2 - x1
                bh = y2 - y1
                cx = (x1 + x2) * 0.5 / fw
                cy = (y1 + y2) * 0.5 / fh
                nw = bw / fw
                nh = bh / fh
                yolo_lines.append(f"{b['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                if b["track_id"] > 0:
                    mot_lines.append(
                        f"{f + 1},{b['track_id']},{x1:.2f},{y1:.2f},{bw:.2f},{bh:.2f},1,{b['class_id']},1.0"
                    )

            (labels_dir / f"{img_stem}.txt").write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )

            if frame_ignores.get(f):
                ignore_export[img_path.name] = frame_ignores[f]

        (gt_dir / "gt.txt").write_text(("\n".join(mot_lines) + "\n") if mot_lines else "", encoding="utf-8")
        (split_dir / "ignore_regions.json").write_text(json.dumps(ignore_export, indent=2), encoding="utf-8")

        # Render QA preview images directly from exported YOLO .txt files
        qa_preview_files: List[str] = []
        if args.qa_previews > 0 and frames_meta:
            qa_dir = args.output_root / "qa_previews"
            sample_indices = sorted(
                set(
                    int(round(i * (len(frames_meta) - 1) / max(1, args.qa_previews - 1)))
                    for i in range(args.qa_previews)
                )
            )
            for idx_f in sample_indices:
                stem = Path(str(frames_meta[idx_f]["name"]).replace("\\", "/")).stem
                ip = split_dir / "images" / f"{stem}.jpg"
                lp = labels_dir / f"{stem}.txt"
                op = qa_dir / f"{split_name}_f{idx_f:03d}_{stem}_qa.jpg"
                _render_yolo_qa_preview(ip, lp, id_to_name, op, f"{split_name} (cvat f={idx_f})")
                qa_preview_files.append(str(op))

        total_boxes = sum(class_counts.values())
        for cid in sorted(id_to_name.keys()):
            cname = id_to_name[cid]
            cnt = int(class_counts.get(cname, 0))
            csv_rows.append(
                {
                    "split": split_name,
                    "class_id": cid,
                    "class_name": cname,
                    "count": cnt,
                    "share_pct": round(100.0 * cnt / total_boxes, 2) if total_boxes else 0.0,
                    "small_lt32": int(per_class_scale[cname].get("small_lt32", 0)),
                    "medium_32_96": int(per_class_scale[cname].get("medium_32_96", 0)),
                    "large_ge96": int(per_class_scale[cname].get("large_ge96", 0)),
                    "manual": int(per_class_source[cname].get("manual", 0)),
                    "semi_auto": int(per_class_source[cname].get("semi-auto", 0)),
                    "auto": int(per_class_source[cname].get("auto", 0)),
                }
            )

        summary["splits"][split_name] = {
            "task_id": int(tdata["task"]["id"]),
            "total_frames": len(frames_meta),
            "exported_label_files": len(list(labels_dir.glob("*.txt"))),
            "missing_images": missing_images,
            "zero_box_frames_count": len(zero_box_frames),
            "zero_box_frames": zero_box_frames[:20],
            "total_boxes_6cls": total_boxes,
            "avg_boxes_per_frame": round(total_boxes / max(1, len(frames_meta)), 2),
            "total_ignore_boxes": sum(len(v) for v in ignore_export.values()),
            "mot_gt_rows": len(mot_lines),
            "clamped_boxes": clamped_count,
            "dropped_tiny_boxes": dropped_small_count,
            "unknown_label_boxes": unknown_label_count,
            "duplicate_high_iou_pairs_count": len(dup_warnings),
            "duplicate_high_iou_samples": dup_warnings[:15],
            "scale_distribution": {
                k: {
                    "count": int(scale_counts.get(k, 0)),
                    "share_pct": round(100.0 * scale_counts.get(k, 0) / max(1, total_boxes), 2),
                }
                for k in ("small_lt32", "medium_32_96", "large_ge96")
            },
            "box_sources": dict(source_counts),
            "per_class": {
                id_to_name[cid]: {
                    "class_id": cid,
                    "count": int(class_counts.get(id_to_name[cid], 0)),
                    "share_pct": round(100.0 * class_counts.get(id_to_name[cid], 0) / max(1, total_boxes), 2),
                }
                for cid in sorted(id_to_name.keys())
            },
            "per_job": per_job_stats,
            "qa_preview_files": qa_preview_files,
        }

    csv_path = args.output_root / "class_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "split",
                "class_id",
                "class_name",
                "count",
                "share_pct",
                "small_lt32",
                "medium_32_96",
                "large_ge96",
                "manual",
                "semi_auto",
                "auto",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    summary_path = args.output_root / "export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Backup dir : {backup_dir}")
    print(f"Summary    : {summary_path}")
    print(f"Class CSV  : {csv_path}")
    for split_name, st in summary["splits"].items():
        print(
            f"[{split_name}] files={st['exported_label_files']}/{st['total_frames']} | "
            f"boxes={st['total_boxes_6cls']} (avg {st['avg_boxes_per_frame']}/fr) | "
            f"ignore={st['total_ignore_boxes']} | mot_rows={st['mot_gt_rows']} | "
            f"clamped={st['clamped_boxes']} dropped_tiny={st['dropped_tiny_boxes']} "
            f"dup_iou>={args.dup_iou}: {st['duplicate_high_iou_pairs_count']}"
        )
        print(f"   per_class: {st['per_class']}")
        print(f"   scale    : {st['scale_distribution']}")
        print(f"   sources  : {st['box_sources']}")


if __name__ == "__main__":
    main()
