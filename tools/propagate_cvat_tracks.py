from __future__ import annotations

import argparse
import base64
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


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


def _estimate_homography(prev_gray: np.ndarray, curr_gray: np.ndarray, scale: float = 0.5) -> np.ndarray:
    eye = np.eye(3, dtype=np.float64)
    p_s = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    c_s = cv2.resize(curr_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    pts0 = cv2.goodFeaturesToTrack(p_s, maxCorners=1200, qualityLevel=0.008, minDistance=10, blockSize=5)
    if pts0 is None or len(pts0) < 16:
        return eye

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        p_s,
        c_s,
        pts0,
        None,
        winSize=(25, 25),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    if pts1 is None or status is None:
        return eye
    valid = status.reshape(-1) == 1
    if int(np.sum(valid)) < 12:
        return eye

    src = pts0[valid].reshape(-1, 2) / scale
    dst = pts1[valid].reshape(-1, 2) / scale
    h_mat, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if h_mat is None or mask is None or int(np.sum(mask)) < 10:
        aff, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if aff is None or inl is None or int(np.sum(inl)) < 8:
            return eye
        h_mat = np.vstack([aff.astype(np.float64), [0.0, 0.0, 1.0]])
    return h_mat.astype(np.float64)


def _warp_box_h(box: np.ndarray, h_mat: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pts = np.array([[[cx, cy], [cx + 1.0, cy], [cx, cy + 1.0]]], dtype=np.float64)
    wpts = cv2.perspectiveTransform(pts, h_mat)[0]
    ncx, ncy = float(wpts[0, 0]), float(wpts[0, 1])
    dx = wpts[1] - wpts[0]
    dy = wpts[2] - wpts[0]
    det = abs(float(dx[0] * dy[1] - dx[1] * dy[0]))
    scale = float(np.clip(np.sqrt(max(det, 1e-6)), 0.85, 1.15))
    nw, nh = bw * scale, bh * scale
    return np.array([ncx - 0.5 * nw, ncy - 0.5 * nh, ncx + 0.5 * nw, ncy + 0.5 * nh], dtype=np.float32)


def _extract_patch(img_bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    h, w = img_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(float(box[0])))))
    y1 = max(0, min(h - 1, int(round(float(box[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    return img_bgr[y1:y2, x1:x2].copy()


def _refine_with_templates(
    curr_bgr: np.ndarray,
    pred_box: np.ndarray,
    prev_tpl: np.ndarray | None,
    anchor_tpl: np.ndarray | None,
    search_pad: int = 22,
) -> Tuple[np.ndarray, float]:
    h, w = curr_bgr.shape[:2]
    bw = max(6, int(round(float(pred_box[2] - pred_box[0]))))
    bh = max(6, int(round(float(pred_box[3] - pred_box[1]))))
    px1 = int(round(float(pred_box[0])))
    py1 = int(round(float(pred_box[1])))

    sx1 = max(0, px1 - search_pad)
    sy1 = max(0, py1 - search_pad)
    sx2 = min(w, px1 + bw + search_pad)
    sy2 = min(h, py1 + bh + search_pad)

    roi = curr_bgr[sy1:sy2, sx1:sx2]
    if roi.shape[0] <= bh or roi.shape[1] <= bw:
        return pred_box, 0.0

    score_map = None
    weight_sum = 0.0

    for tpl, weight in ((prev_tpl, 0.65), (anchor_tpl, 0.35)):
        if tpl is None or tpl.size == 0:
            continue
        tpl_r = cv2.resize(tpl, (bw, bh), interpolation=cv2.INTER_LINEAR)
        res = cv2.matchTemplate(roi, tpl_r, cv2.TM_CCOEFF_NORMED)
        if score_map is None:
            score_map = res * weight
        else:
            score_map += res * weight
        weight_sum += weight

    if score_map is None or weight_sum <= 0.0:
        return pred_box, 0.0

    score_map = score_map / weight_sum
    _, max_val, _, max_loc = cv2.minMaxLoc(score_map)
    best_x1 = float(sx1 + max_loc[0])
    best_y1 = float(sy1 + max_loc[1])

    if max_val < 0.42:
        return pred_box, float(max_val)

    refined = np.array([best_x1, best_y1, best_x1 + bw, best_y1 + bh], dtype=np.float32)
    return refined, float(max_val)


def _visible_ratio(box: np.ndarray, w: int, h: int) -> float:
    bw = max(0.0, float(box[2] - box[0]))
    bh = max(0.0, float(box[3] - box[1]))
    area = bw * bh
    if area <= 0.0:
        return 0.0
    ix1 = max(0.0, float(box[0]))
    iy1 = max(0.0, float(box[1]))
    ix2 = min(float(w), float(box[2]))
    iy2 = min(float(h), float(box[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / area


def _clip_box(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1 = float(np.clip(box[0], 0.0, w - 1.0))
    y1 = float(np.clip(box[1], 0.0, h - 1.0))
    x2 = float(np.clip(box[2], x1 + 1.0, float(w)))
    y2 = float(np.clip(box[3], y1 + 1.0, float(h)))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Propagate manual CVAT tracks forward using Homography + template refinement.")
    parser.add_argument("--cvat-url", type=str, default="http://localhost:8080")
    parser.add_argument("--username", type=str, default="admin")
    parser.add_argument("--password", type=str, default="admin1234")
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--share-root", type=Path, default=Path("data/processed/visdrone_custom"))
    parser.add_argument("--from-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=15)
    parser.add_argument("--search-pad", type=int, default=22)
    parser.add_argument("--min-score", type=float, default=0.32)
    parser.add_argument("--min-visible", type=float, default=0.40)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = base64.b64encode(f"{args.username}:{args.password}".encode("ascii")).decode("ascii")
    auth_header = f"Basic {token}"

    job_info = _cvat_request(args.cvat_url, f"/api/jobs/{args.job_id}", auth_header)
    start_frame = int(job_info["start_frame"])
    stop_frame = int(job_info["stop_frame"])
    end_frame = min(stop_frame, args.end_frame)

    task_info = _cvat_request(args.cvat_url, f"/api/tasks/{job_info['task_id']}", auth_header)
    labels_resp = _cvat_request(args.cvat_url, f"/api/labels?project_id={task_info['project_id']}&page_size=100", auth_header)
    label_names: Dict[int, str] = {int(x["id"]): str(x["name"]) for x in labels_resp.get("results", [])}

    meta = _cvat_request(args.cvat_url, f"/api/jobs/{args.job_id}/data/meta", auth_header)
    frames_meta = meta.get("frames", [])
    ann = _cvat_request(args.cvat_url, f"/api/jobs/{args.job_id}/annotations", auth_header)

    manual_tracks = [t for t in ann.get("tracks", []) if t.get("source") == "manual"]
    if not manual_tracks:
        print(f"No manual tracks found in Job #{args.job_id}.")
        return

    needed_end_local = end_frame - start_frame
    imgs: Dict[int, np.ndarray] = {}
    grays: Dict[int, np.ndarray] = {}
    for local_idx in range(0, needed_end_local + 1):
        fnum = start_frame + local_idx
        rel_name = str(frames_meta[local_idx]["name"]).lstrip("/")
        img_path = args.share_root / rel_name
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        imgs[fnum] = img
        grays[fnum] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img_h, img_w = imgs[start_frame].shape[:2]

    homographies: Dict[Tuple[int, int], np.ndarray] = {}
    for fnum in range(start_frame + 1, end_frame + 1):
        homographies[(fnum - 1, fnum)] = _estimate_homography(grays[fnum - 1], grays[fnum])

    updated_tracks_payload: List[dict] = []
    propagated_per_frame: Dict[int, List[Tuple[str, np.ndarray, int]]] = {f: [] for f in range(start_frame, end_frame + 1)}

    for tr in manual_tracks:
        tshapes = sorted(tr.get("shapes", []), key=lambda s: int(s["frame"]))
        if not tshapes:
            continue

        if args.from_frame is not None:
            if (
                len(tshapes) >= 2
                and tshapes[-1].get("outside", False)
                and int(tshapes[-1]["frame"]) == args.from_frame + 1
                and not tshapes[-2].get("outside", False)
                and int(tshapes[-2]["frame"]) == args.from_frame
            ):
                tshapes = tshapes[:-1]
            if int(tshapes[-1]["frame"]) != args.from_frame or tshapes[-1].get("outside", False):
                continue

        last_kf = tshapes[-1]
        last_f = int(last_kf["frame"])
        if last_kf.get("outside", False) or last_f >= end_frame:
            continue

        cur_box = np.asarray(last_kf["points"], dtype=np.float32)
        anchor_tpl = _extract_patch(imgs[last_f], cur_box)
        prev_tpl = anchor_tpl

        residual_vel = np.zeros(2, dtype=np.float32)
        if len(tshapes) >= 2:
            prev_kf = tshapes[-2]
            pf = int(prev_kf["frame"])
            if pf == last_f - 1 and not prev_kf.get("outside", False) and (pf, last_f) in homographies:
                warped_prev = _warp_box_h(np.asarray(prev_kf["points"], dtype=np.float32), homographies[(pf, last_f)])
                pcx = 0.5 * (warped_prev[0] + warped_prev[2])
                pcy = 0.5 * (warped_prev[1] + warped_prev[3])
                ccx = 0.5 * (cur_box[0] + cur_box[2])
                ccy = 0.5 * (cur_box[1] + cur_box[3])
                res_dx = float(np.clip(ccx - pcx, -18.0, 18.0))
                res_dy = float(np.clip(ccy - pcy, -18.0, 18.0))
                cname = label_names.get(int(tr["label_id"]), "")
                if cname in ("person", "motorbike", "bicycle", "car", "truck"):
                    residual_vel = np.array([res_dx * 0.55, res_dy * 0.55], dtype=np.float32)

        for s in tshapes:
            sf = int(s["frame"])
            if start_frame <= sf <= end_frame and not s.get("outside", False):
                propagated_per_frame[sf].append(
                    (label_names.get(int(tr["label_id"]), str(tr["label_id"])), np.asarray(s["points"], dtype=np.float32), int(tr["id"]))
                )

        new_shapes = [dict(s) for s in tshapes]
        low_streak = 0
        ended_at = None

        for fnum in range(last_f + 1, end_frame + 1):
            h_mat = homographies[(fnum - 1, fnum)]
            warped = _warp_box_h(cur_box, h_mat)
            warped[0] += residual_vel[0]
            warped[2] += residual_vel[0]
            warped[1] += residual_vel[1]
            warped[3] += residual_vel[1]

            vis_r = _visible_ratio(warped, img_w, img_h)
            clipped_pred = _clip_box(warped, img_w, img_h)
            if vis_r < args.min_visible or (clipped_pred[2] - clipped_pred[0]) < 8.0 or (clipped_pred[3] - clipped_pred[1]) < 8.0:
                ended_at = fnum
                break

            refined, score = _refine_with_templates(
                imgs[fnum],
                clipped_pred,
                prev_tpl=prev_tpl,
                anchor_tpl=anchor_tpl,
                search_pad=args.search_pad,
            )
            refined = _clip_box(refined, img_w, img_h)

            if score < args.min_score:
                low_streak += 1
                if low_streak >= 3:
                    ended_at = fnum
                    break
                next_box = clipped_pred
            else:
                low_streak = 0
                next_box = refined
                new_prev = _extract_patch(imgs[fnum], next_box)
                if new_prev is not None:
                    prev_tpl = new_prev
                if label_names.get(int(tr["label_id"]), "") in ("person", "motorbike", "bicycle", "car", "truck"):
                    wcx = 0.5 * (clipped_pred[0] + clipped_pred[2])
                    wcy = 0.5 * (clipped_pred[1] + clipped_pred[3])
                    ncx = 0.5 * (next_box[0] + next_box[2])
                    ncy = 0.5 * (next_box[1] + next_box[3])
                    residual_vel = 0.6 * residual_vel + 0.4 * np.array(
                        [np.clip(ncx - wcx, -14.0, 14.0), np.clip(ncy - wcy, -14.0, 14.0)], dtype=np.float32
                    )

            pts = [round(float(next_box[i]), 2) for i in range(4)]
            new_shapes.append(
                {
                    "type": "rectangle",
                    "occluded": False,
                    "outside": False,
                    "z_order": 0,
                    "rotation": 0.0,
                    "points": pts,
                    "frame": fnum,
                    "attributes": [],
                }
            )
            propagated_per_frame[fnum].append(
                (label_names.get(int(tr["label_id"]), str(tr["label_id"])), next_box, int(tr["id"]))
            )
            cur_box = next_box

        outside_frame = ended_at if ended_at is not None else (end_frame + 1)
        if outside_frame <= stop_frame:
            last_pts = new_shapes[-1]["points"]
            new_shapes.append(
                {
                    "type": "rectangle",
                    "occluded": False,
                    "outside": True,
                    "z_order": 0,
                    "rotation": 0.0,
                    "points": last_pts,
                    "frame": outside_frame,
                    "attributes": [],
                }
            )

        tr_copy = dict(tr)
        tr_copy["shapes"] = new_shapes
        updated_tracks_payload.append(tr_copy)

    print(
        f"Propagated {len(updated_tracks_payload)} manual tracks in Job #{args.job_id} up to frame {end_frame}."
    )
    anchor_f = args.from_frame if args.from_frame is not None else start_frame
    span_len = max(1, end_frame - anchor_f)
    check_frames = sorted({anchor_f, anchor_f + span_len // 3, anchor_f + (2 * span_len) // 3, end_frame})
    for fnum in check_frames:
        if fnum in propagated_per_frame:
            print(f"  Frame {fnum:3d}: {len(propagated_per_frame[fnum])} active manual boxes")

    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        colors = {
            "person": (94, 197, 34),
            "boat": (212, 182, 6),
            "motorbike": (249, 121, 232),
            "bicycle": (248, 189, 56),
            "truck": (22, 115, 249),
            "car": (68, 68, 239),
            "ignore": (184, 163, 148),
        }
        for fnum in check_frames[1:]:
            if fnum not in imgs:
                continue
            vis = imgs[fnum].copy()
            for cname, box, tid in propagated_per_frame[fnum]:
                x1, y1, x2, y2 = [int(round(float(v))) for v in box]
                col = colors.get(cname, (255, 255, 255))
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis, f"{cname}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            out_p = args.preview_dir / f"prop_job{args.job_id}_f{fnum:03d}.jpg"
            cv2.imwrite(str(out_p), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            print(f"Saved preview -> {out_p}")

    if args.apply and updated_tracks_payload:
        _cvat_request(
            args.cvat_url,
            f"/api/jobs/{args.job_id}/annotations?action=update",
            auth_header,
            method="PATCH",
            payload={"shapes": [], "tracks": updated_tracks_payload, "tags": []},
        )
        print(f"APPLIED {len(updated_tracks_payload)} updated manual tracks to CVAT Job #{args.job_id}.")


if __name__ == "__main__":
    main()
