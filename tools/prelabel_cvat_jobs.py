from __future__ import annotations

import argparse
import base64
import json
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

VISDRONE_TO_CUSTOM = {
    0: "person",
    1: "person",
    2: "bicycle",
    3: "car",
    5: "truck",
    9: "motorbike",
}

COCO_TO_CUSTOM = {
    8: "boat",
}


def _cvat_request(
    base_url: str,
    path: str,
    auth_header: str,
    method: str = "GET",
    payload: dict | None = None,
) -> dict:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": auth_header}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def _nms_and_merge_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
    iom_thresh: float = 0.78,
) -> List[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    keep: List[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-9), 0.0)
        min_area = np.minimum(areas[i], areas[rest])
        iom = np.where(min_area > 0.0, inter / np.maximum(min_area, 1e-9), 0.0)
        order = rest[(iou < iou_thresh) & (iom < iom_thresh)]
    return keep


def _tile_regions(w: int, h: int) -> List[Tuple[int, int, int, int]]:
    tw = int(round(w * 0.5625))
    th = int(round(h * 0.574))
    return [
        (0, 0, tw, th),
        (w - tw, 0, w, th),
        (0, h - th, tw, h),
        (w - tw, h - th, w, h),
    ]


def _is_cut_by_internal_edge(
    box: np.ndarray,
    tile: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    margin: float = 3.0,
) -> bool:
    tx1, ty1, tx2, ty2 = tile
    bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if tx1 > 0 and bx1 <= tx1 + margin:
        return True
    if ty1 > 0 and by1 <= ty1 + margin:
        return True
    if tx2 < img_w and bx2 >= tx2 - margin:
        return True
    if ty2 < img_h and by2 >= ty2 - margin:
        return True
    return False


def _run_dual_on_image(
    img_bgr: np.ndarray,
    visdrone_model: YOLO,
    coco_model: YOLO,
    imgsz: int,
    visdrone_conf: float,
    boat_conf: float,
    nms_iou: float,
    min_side_px: float,
    device: int | str,
    tiled: bool,
) -> List[Tuple[str, np.ndarray, float]]:
    h, w = img_bgr.shape[:2]
    by_class: Dict[str, List[Tuple[np.ndarray, float]]] = {}

    passes: List[Tuple[np.ndarray, Tuple[int, int, int, int], int, bool]] = [
        (img_bgr, (0, 0, w, h), imgsz, False)
    ]
    if tiled:
        tile_imgsz = min(960, imgsz)
        for tx1, ty1, tx2, ty2 in _tile_regions(w, h):
            passes.append((img_bgr[ty1:ty2, tx1:tx2], (tx1, ty1, tx2, ty2), tile_imgsz, True))

    for crop, tile, sz, is_tile in passes:
        ox, oy = tile[0], tile[1]

        v_res = visdrone_model.predict(
            crop,
            imgsz=sz,
            conf=visdrone_conf,
            iou=nms_iou,
            max_det=500,
            device=device,
            verbose=False,
        )[0]
        if v_res.boxes is not None and len(v_res.boxes) > 0:
            v_boxes = v_res.boxes.xyxy.detach().cpu().numpy()
            v_cls = v_res.boxes.cls.detach().cpu().numpy().astype(int)
            v_conf = v_res.boxes.conf.detach().cpu().numpy()
            for box, cid, sc in zip(v_boxes, v_cls, v_conf):
                cname = VISDRONE_TO_CUSTOM.get(int(cid))
                if cname is None:
                    continue
                gbox = np.array([box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy], dtype=np.float32)
                if (gbox[2] - gbox[0]) < min_side_px or (gbox[3] - gbox[1]) < min_side_px:
                    continue
                if is_tile and _is_cut_by_internal_edge(gbox, tile, w, h):
                    continue
                by_class.setdefault(cname, []).append((gbox, float(sc)))

        c_res = coco_model.predict(
            crop,
            imgsz=sz,
            conf=boat_conf,
            iou=nms_iou,
            classes=list(COCO_TO_CUSTOM.keys()),
            max_det=300,
            device=device,
            verbose=False,
        )[0]
        if c_res.boxes is not None and len(c_res.boxes) > 0:
            c_boxes = c_res.boxes.xyxy.detach().cpu().numpy()
            c_cls = c_res.boxes.cls.detach().cpu().numpy().astype(int)
            c_conf = c_res.boxes.conf.detach().cpu().numpy()
            for box, cid, sc in zip(c_boxes, c_cls, c_conf):
                cname = COCO_TO_CUSTOM.get(int(cid))
                if cname is None:
                    continue
                gbox = np.array([box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy], dtype=np.float32)
                if (gbox[2] - gbox[0]) < min_side_px or (gbox[3] - gbox[1]) < min_side_px:
                    continue
                if is_tile and _is_cut_by_internal_edge(gbox, tile, w, h):
                    continue
                by_class.setdefault(cname, []).append((gbox, float(sc)))

    merged: List[Tuple[str, np.ndarray, float]] = []
    for cname, items in by_class.items():
        boxes_arr = np.asarray([it[0] for it in items], dtype=np.float32)
        scores_arr = np.asarray([it[1] for it in items], dtype=np.float32)
        keep_idx = _nms_and_merge_class(boxes_arr, scores_arr, iou_thresh=0.45, iom_thresh=0.78)
        for k in keep_idx:
            merged.append((cname, boxes_arr[k], float(scores_arr[k])))
    return merged


def _run_custom_on_image(
    img_bgr: np.ndarray,
    custom_model: YOLO,
    imgsz: int,
    conf: float,
    nms_iou: float,
    min_side_px: float,
    device: int | str,
    tiled: bool,
) -> List[Tuple[str, np.ndarray, float]]:
    h, w = img_bgr.shape[:2]
    names = {int(k): str(v) for k, v in custom_model.names.items()}
    by_class: Dict[str, List[Tuple[np.ndarray, float]]] = {}

    passes: List[Tuple[np.ndarray, Tuple[int, int, int, int], int, bool]] = [
        (img_bgr, (0, 0, w, h), imgsz, False)
    ]
    if tiled:
        tile_imgsz = min(960, imgsz)
        for tx1, ty1, tx2, ty2 in _tile_regions(w, h):
            passes.append((img_bgr[ty1:ty2, tx1:tx2], (tx1, ty1, tx2, ty2), tile_imgsz, True))

    for crop, tile, sz, is_tile in passes:
        ox, oy = tile[0], tile[1]
        res = custom_model.predict(
            crop,
            imgsz=sz,
            conf=conf,
            iou=nms_iou,
            max_det=500,
            device=device,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
            confs = res.boxes.conf.detach().cpu().numpy()
            for box, cid, sc in zip(boxes, cls_ids, confs):
                cname = names.get(int(cid))
                if cname is None:
                    continue
                gbox = np.array([box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy], dtype=np.float32)
                if (gbox[2] - gbox[0]) < min_side_px or (gbox[3] - gbox[1]) < min_side_px:
                    continue
                if is_tile and _is_cut_by_internal_edge(gbox, tile, w, h):
                    continue
                by_class.setdefault(cname, []).append((gbox, float(sc)))

    merged: List[Tuple[str, np.ndarray, float]] = []
    for cname, items in by_class.items():
        boxes_arr = np.asarray([it[0] for it in items], dtype=np.float32)
        scores_arr = np.asarray([it[1] for it in items], dtype=np.float32)
        keep_idx = _nms_and_merge_class(boxes_arr, scores_arr, iou_thresh=0.45, iom_thresh=0.78)
        for k in keep_idx:
            merged.append((cname, boxes_arr[k], float(scores_arr[k])))
    return merged


def _estimate_affine_cmc(prev_gray: np.ndarray, curr_gray: np.ndarray, scale: float = 0.5) -> np.ndarray:
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    p_small = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    c_small = cv2.resize(curr_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    pts0 = cv2.goodFeaturesToTrack(p_small, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=5)
    if pts0 is None or len(pts0) < 12:
        return identity

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        p_small,
        c_small,
        pts0,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if pts1 is None or status is None:
        return identity
    valid = status.reshape(-1) == 1
    if int(np.sum(valid)) < 8:
        return identity

    src = pts0[valid].reshape(-1, 2) / scale
    dst = pts1[valid].reshape(-1, 2) / scale
    mat, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if mat is None or inliers is None or int(np.sum(inliers)) < 6:
        return identity
    return mat.astype(np.float32)


def _warp_box(box: np.ndarray, affine: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32)
    warped = corners @ affine.T
    nx1 = float(np.clip(np.min(warped[:, 0]), 0.0, w))
    ny1 = float(np.clip(np.min(warped[:, 1]), 0.0, h))
    nx2 = float(np.clip(np.max(warped[:, 0]), 0.0, w))
    ny2 = float(np.clip(np.max(warped[:, 1]), 0.0, h))
    return np.array([nx1, ny1, nx2, ny2], dtype=np.float32)


def _box_iou_pair(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class _Track:
    cname: str
    pred_box: np.ndarray
    last_frame: int
    missed: int = 0
    max_conf: float = 0.0
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    obs: List[Tuple[int, np.ndarray]] = field(default_factory=list)


def _link_tracks_cmc(
    per_frame_dets: List[Tuple[int, List[Tuple[str, np.ndarray, float]]]],
    affines: List[np.ndarray],
    img_w: int,
    img_h: int,
    max_age: int = 4,
) -> List[_Track]:
    active: List[_Track] = []
    finished: List[_Track] = []

    for step_idx, (frame_num, dets) in enumerate(per_frame_dets):
        affine = affines[step_idx]
        for tr in active:
            warped = _warp_box(tr.pred_box, affine, img_w, img_h)
            damp = 0.45 if tr.missed == 0 else 0.20
            pred = warped + tr.vel * damp
            pred[0] = np.clip(pred[0], 0.0, img_w)
            pred[1] = np.clip(pred[1], 0.0, img_h)
            pred[2] = np.clip(pred[2], pred[0] + 1.0, img_w)
            pred[3] = np.clip(pred[3], pred[1] + 1.0, img_h)
            tr.pred_box = pred

        det_by_cls: Dict[str, List[int]] = {}
        for d_idx, (cname, _, _) in enumerate(dets):
            det_by_cls.setdefault(cname, []).append(d_idx)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        classes_present = set(tr.cname for tr in active) & set(det_by_cls.keys())
        for cname in classes_present:
            t_indices = [ti for ti, tr in enumerate(active) if tr.cname == cname]
            d_indices = det_by_cls[cname]
            cost = np.full((len(t_indices), len(d_indices)), 1e6, dtype=np.float32)

            for r, ti in enumerate(t_indices):
                tb = active[ti].pred_box
                tcx = 0.5 * (tb[0] + tb[2])
                tcy = 0.5 * (tb[1] + tb[3])
                tdiag = float(np.hypot(tb[2] - tb[0], tb[3] - tb[1]))
                scale_ref = max(tdiag, 32.0)

                for c, di in enumerate(d_indices):
                    db = dets[di][1]
                    iou = _box_iou_pair(tb, db)
                    dcx = 0.5 * (db[0] + db[2])
                    dcy = 0.5 * (db[1] + db[3])
                    dist = float(np.hypot(dcx - tcx, dcy - tcy))
                    norm_dist = dist / scale_ref

                    tw, th = max(1.0, float(tb[2] - tb[0])), max(1.0, float(tb[3] - tb[1]))
                    dw, dh = max(1.0, float(db[2] - db[0])), max(1.0, float(db[3] - db[1]))
                    size_ratio = max(tw / dw, dw / tw, th / dh, dh / th)

                    if size_ratio > 2.6:
                        continue
                    if iou >= 0.12 or norm_dist <= 1.25:
                        cost[r, c] = (1.0 - iou) + 0.45 * norm_dist

            pairs = []
            for r in range(len(t_indices)):
                for c in range(len(d_indices)):
                    if cost[r, c] < 1.35:
                        pairs.append((float(cost[r, c]), r, c))
            pairs.sort(key=lambda x: x[0])
            used_r: set[int] = set()
            used_c: set[int] = set()
            for _, r, c in pairs:
                if r in used_r or c in used_c:
                    continue
                used_r.add(r)
                used_c.add(c)
                ti = t_indices[int(r)]
                di = d_indices[int(c)]
                tr = active[ti]
                _, db, sc = dets[di]
                delta = db - tr.pred_box
                tr.vel = 0.5 * tr.vel + 0.5 * delta
                tr.pred_box = db.copy()
                tr.last_frame = frame_num
                tr.missed = 0
                tr.max_conf = max(tr.max_conf, sc)
                tr.obs.append((frame_num, db.copy()))
                matched_tracks.add(ti)
                matched_dets.add(di)

        still_active: List[_Track] = []
        for ti, tr in enumerate(active):
            if ti in matched_tracks:
                still_active.append(tr)
            else:
                tr.missed += 1
                if tr.missed <= max_age:
                    still_active.append(tr)
                else:
                    finished.append(tr)
        active = still_active

        for di, (cname, db, sc) in enumerate(dets):
            if di in matched_dets:
                continue
            active.append(
                _Track(
                    cname=cname,
                    pred_box=db.copy(),
                    last_frame=frame_num,
                    missed=0,
                    max_conf=sc,
                    obs=[(frame_num, db.copy())],
                )
            )

    finished.extend(active)
    return finished


def _rdp_keyframes(
    obs: List[Tuple[int, np.ndarray]],
    eps_px: float = 3.5,
    max_gap: int = 8,
) -> List[Tuple[int, np.ndarray]]:
    if len(obs) <= 2:
        return obs

    f0, b0 = obs[0]
    f1, b1 = obs[-1]
    span = max(1, f1 - f0)

    max_err = -1.0
    split_idx = -1
    for i in range(1, len(obs) - 1):
        fi, bi = obs[i]
        alpha = (fi - f0) / float(span)
        interp = b0 + alpha * (b1 - b0)
        err = float(np.max(np.abs(bi - interp)))
        if err > max_err:
            max_err = err
            split_idx = i

    if max_err > eps_px or span > max_gap:
        if split_idx < 0:
            split_idx = len(obs) // 2
        left = _rdp_keyframes(obs[: split_idx + 1], eps_px=eps_px, max_gap=max_gap)
        right = _rdp_keyframes(obs[split_idx:], eps_px=eps_px, max_gap=max_gap)
        return left[:-1] + right
    return [obs[0], obs[-1]]


def _build_cvat_tracks(
    tracks: List[_Track],
    label_id_map: Dict[str, int],
    start_frame: int,
    stop_frame: int,
    min_track_len: int,
    single_frame_keep_conf: float,
    rdp_eps: float,
    rdp_max_gap: int,
) -> Tuple[List[dict], Counter, int, int]:
    payload: List[dict] = []
    cls_tracks = Counter()
    total_keyframes = 0
    total_covered_frames = 0

    for tr in tracks:
        lid = label_id_map.get(tr.cname)
        if lid is None:
            continue
        is_edge_frame = (tr.obs[0][0] == start_frame) or (tr.obs[-1][0] == stop_frame)
        if len(tr.obs) < min_track_len and tr.max_conf < single_frame_keep_conf and not is_edge_frame:
            continue

        kfs = _rdp_keyframes(tr.obs, eps_px=rdp_eps, max_gap=rdp_max_gap)
        shapes = []
        for fnum, box in kfs:
            pts = [round(float(box[0]), 2), round(float(box[1]), 2), round(float(box[2]), 2), round(float(box[3]), 2)]
            shapes.append(
                {
                    "type": "rectangle",
                    "occluded": False,
                    "outside": False,
                    "z_order": 0,
                    "rotation": 0.0,
                    "points": pts,
                    "frame": int(fnum),
                    "attributes": [],
                }
            )

        last_f, last_b = kfs[-1]
        if last_f < stop_frame:
            pts = [
                round(float(last_b[0]), 2),
                round(float(last_b[1]), 2),
                round(float(last_b[2]), 2),
                round(float(last_b[3]), 2),
            ]
            shapes.append(
                {
                    "type": "rectangle",
                    "occluded": False,
                    "outside": True,
                    "z_order": 0,
                    "rotation": 0.0,
                    "points": pts,
                    "frame": int(last_f + 1),
                    "attributes": [],
                }
            )

        payload.append(
            {
                "frame": int(kfs[0][0]),
                "label_id": lid,
                "group": 0,
                "source": "auto",
                "shapes": shapes,
                "attributes": [],
            }
        )
        cls_tracks[tr.cname] += 1
        total_keyframes += len(kfs)
        total_covered_frames += (int(last_f) - int(kfs[0][0]) + 1)

    return payload, cls_tracks, total_keyframes, total_covered_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-label specific CVAT jobs using pretrained or custom YOLO models.")
    parser.add_argument("--cvat-url", type=str, default="http://localhost:8080")
    parser.add_argument("--username", type=str, default="admin")
    parser.add_argument("--password", type=str, default="admin1234")
    parser.add_argument("--project-id", type=int, default=1)
    parser.add_argument("--job-ids", type=int, nargs="+", required=True)
    parser.add_argument("--share-root", type=Path, default=Path("data/processed/visdrone_custom"))
    parser.add_argument("--custom-weights", type=Path, default=None)
    parser.add_argument("--visdrone-weights", type=Path, default=Path("weights/pretrained/yolo11m_visdrone.pt"))
    parser.add_argument("--coco-weights", type=Path, default=Path("weights/pretrained/yolo11s_coco.pt"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--visdrone-conf", type=float, default=0.28)
    parser.add_argument("--boat-conf", type=float, default=0.23)
    parser.add_argument("--custom-conf", type=float, default=0.28)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--min-side-px", type=float, default=12.0)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--as-tracks", action="store_true")
    parser.add_argument("--max-age", type=int, default=4)
    parser.add_argument("--min-track-len", type=int, default=2)
    parser.add_argument("--single-frame-conf", type=float, default=0.55)
    parser.add_argument("--rdp-eps", type=float, default=3.5)
    parser.add_argument("--rdp-max-gap", type=int, default=8)
    parser.add_argument("--replace-auto", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = base64.b64encode(f"{args.username}:{args.password}".encode("ascii")).decode("ascii")
    auth_header = f"Basic {token}"

    labels_resp = _cvat_request(args.cvat_url, f"/api/labels?project_id={args.project_id}&page_size=100", auth_header)
    label_id_map: Dict[str, int] = {item["name"]: int(item["id"]) for item in labels_resp.get("results", [])}
    if not label_id_map:
        raise RuntimeError(f"No labels found in CVAT project {args.project_id}")

    device = 0 if torch.cuda.is_available() else "cpu"
    if args.custom_weights is not None:
        custom_model = YOLO(str(args.custom_weights))
        visdrone_model = None
        coco_model = None
    else:
        custom_model = None
        visdrone_model = YOLO(str(args.visdrone_weights))
        coco_model = YOLO(str(args.coco_weights))

    for job_id in args.job_ids:
        job_info = _cvat_request(args.cvat_url, f"/api/jobs/{job_id}", auth_header)
        existing = _cvat_request(args.cvat_url, f"/api/jobs/{job_id}/annotations", auth_header)
        ex_shapes = existing.get("shapes", [])
        ex_tracks = existing.get("tracks", [])
        n_existing = len(ex_shapes) + len(ex_tracks)
        n_manual = sum(1 for s in ex_shapes if s.get("source") != "auto") + sum(
            1 for t in ex_tracks if t.get("source") != "auto"
        )

        if n_existing > 0:
            if args.replace_auto and n_manual == 0:
                _cvat_request(args.cvat_url, f"/api/jobs/{job_id}/annotations", auth_header, method="DELETE")
            elif not args.force:
                print(
                    f"SKIP Job #{job_id}: has {n_existing} annotations (manual={n_manual}). "
                    "Pass --replace-auto (if 0 manual) or --force."
                )
                continue

        start_frame = int(job_info["start_frame"])
        stop_frame = int(job_info["stop_frame"])
        meta = _cvat_request(args.cvat_url, f"/api/jobs/{job_id}/data/meta", auth_header)
        frames = meta.get("frames", [])

        per_frame_dets: List[Tuple[int, List[Tuple[str, np.ndarray, float]]]] = []
        affines: List[np.ndarray] = []
        prev_gray = None
        img_w = 1920
        img_h = 1080

        for local_idx, fmeta in enumerate(frames):
            frame_num = start_frame + local_idx
            rel_name = str(fmeta["name"]).lstrip("/")
            img_path = args.share_root / rel_name
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise FileNotFoundError(f"Image not found on disk: {img_path}")
            img_h, img_w = img_bgr.shape[:2]

            if args.as_tracks:
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                if prev_gray is None:
                    affines.append(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
                else:
                    affines.append(_estimate_affine_cmc(prev_gray, gray))
                prev_gray = gray

            if custom_model is not None:
                dets = _run_custom_on_image(
                    img_bgr, custom_model, args.imgsz, args.custom_conf, args.nms_iou, args.min_side_px, device, args.tiled
                )
            else:
                dets = _run_dual_on_image(
                    img_bgr,
                    visdrone_model,
                    coco_model,
                    args.imgsz,
                    args.visdrone_conf,
                    args.boat_conf,
                    args.nms_iou,
                    args.min_side_px,
                    device,
                    args.tiled,
                )
            per_frame_dets.append((frame_num, dets))

        if args.as_tracks:
            linked = _link_tracks_cmc(per_frame_dets, affines, img_w, img_h, max_age=args.max_age)
            tracks_payload, cls_tracks, total_kfs, total_covered = _build_cvat_tracks(
                linked,
                label_id_map,
                start_frame=start_frame,
                stop_frame=stop_frame,
                min_track_len=args.min_track_len,
                single_frame_keep_conf=args.single_frame_conf,
                rdp_eps=args.rdp_eps,
                rdp_max_gap=args.rdp_max_gap,
            )
            batch_size = 200
            for start in range(0, len(tracks_payload), batch_size):
                batch = tracks_payload[start : start + batch_size]
                _cvat_request(
                    args.cvat_url,
                    f"/api/jobs/{job_id}/annotations?action=create",
                    auth_header,
                    method="PATCH",
                    payload={"shapes": [], "tracks": batch, "tags": []},
                )
            summary_str = ", ".join(f"{k}:{v}" for k, v in cls_tracks.most_common())
            print(
                f"OK Job #{job_id} (TRACKS, frames={start_frame}..{stop_frame}, n={len(frames)}): "
                f"{len(tracks_payload)} tracks ({total_kfs} keyframes -> ~{total_covered} interpolated boxes) -> {summary_str}"
            )
        else:
            shapes_payload: List[dict] = []
            cls_counter = Counter()
            for frame_num, dets in per_frame_dets:
                for cname, box, _ in dets:
                    lid = label_id_map.get(cname)
                    if lid is None:
                        continue
                    cls_counter[cname] += 1
                    shapes_payload.append(
                        {
                            "type": "rectangle",
                            "occluded": False,
                            "outside": False,
                            "z_order": 0,
                            "rotation": 0.0,
                            "points": [
                                round(float(box[0]), 2),
                                round(float(box[1]), 2),
                                round(float(box[2]), 2),
                                round(float(box[3]), 2),
                            ],
                            "frame": frame_num,
                            "group": 0,
                            "source": "auto",
                            "attributes": [],
                            "label_id": lid,
                        }
                    )
            batch_size = 1500
            for start in range(0, len(shapes_payload), batch_size):
                batch = shapes_payload[start : start + batch_size]
                _cvat_request(
                    args.cvat_url,
                    f"/api/jobs/{job_id}/annotations?action=create",
                    auth_header,
                    method="PATCH",
                    payload={"shapes": batch, "tracks": [], "tags": []},
                )
            summary_str = ", ".join(f"{k}:{v}" for k, v in cls_counter.most_common())
            print(
                f"OK Job #{job_id} (SHAPES, frames={start_frame}..{stop_frame}, n={len(frames)}): "
                f"uploaded {len(shapes_payload)} shapes -> {summary_str}"
            )


if __name__ == "__main__":
    main()
