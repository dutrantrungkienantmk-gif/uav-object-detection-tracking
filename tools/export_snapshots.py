"""Export annotated per-frame JPG snapshots and an interactive HTML inspector.

Reuses cached predictions (`outputs/<run_tag>/preds.json`) and recorded
per-frame inference timing so frames can be rendered on CPU without re-running detection.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from uav_vod.datasets.visdrone_vid import (  # noqa: E402
    VISDRONE_CLASSES,
    empty_frame_gt,
    list_sequence_frames,
    load_visdrone_vid_annotations,
)
from uav_vod.metrics.detection import evaluate_frame  # noqa: E402
from uav_vod.utils.visualize import render_diagnostic_frame  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export annotated snapshots & HTML error browser.")
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Single run tag to export (matching outputs/<run_tag>/summary.json).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Export all runs that have a summary.json in outputs/<run_tag>/.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/visdrone_vid/VisDrone2019-VID-val"),
        help="VisDrone-VID split folder containing sequences/ and annotations/.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/models.yaml"),
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("outputs"),
        help="Root directory containing per-run folders (`<run_tag>/summary.json`).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/snapshots"),
    )
    parser.add_argument("--step", type=int, default=1, help="Export every N-th frame (1 = all frames).")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="JPEG encoding quality (1-100).")
    return parser.parse_args()


def _load_det_fps_map(csv_path: Path) -> Dict[int, float]:
    fps_map: Dict[int, float] = {}
    if not csv_path.is_file():
        return fps_map
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fid = int(row["frame_id"])
            det_ms = float(row.get("det_ms", 0.0) or 0.0)
            fps_map[fid] = 1000.0 / max(det_ms, 1e-3) if det_ms > 0 else 0.0
    return fps_map


def _build_run_html(summary: dict, records: List[dict], out_html: Path) -> None:
    total = len(records)
    cnt_bg = sum(1 for r in records if r["fp_bg"] > 0)
    cnt_loc = sum(1 for r in records if r["fp_loc"] > 0)
    cnt_cls = sum(1 for r in records if r["fp_cls"] > 0)
    cnt_dup = sum(1 for r in records if r["fp_dup"] > 0)
    cnt_fn_s = sum(1 for r in records if r["fn_small"] > 0)
    cnt_fn_m = sum(1 for r in records if r["fn_medium"] > 0)
    cnt_fn_l = sum(1 for r in records if r["fn_large"] > 0)
    cnt_low_f1 = sum(1 for r in records if r["f1_score"] < 0.50)

    run_tag = html.escape(str(summary["run_tag"]))
    seq_name = html.escape(str(summary["sequence"]))
    data_json = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Snapshots — {run_tag}</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --card: #162032; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --tp: #00beff; --bg-fp: #ef4444; --loc: #f97316; --cls: #e879f9;
    --dup: #a855f7; --fn: #eab308; --gt: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 16px 24px; background: var(--panel); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; }}
  .top-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  h1 {{ margin: 0; font-size: 18px; }}
  a.back {{ color: var(--accent); text-decoration: none; font-size: 13px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; font-size: 12px; }}
  .stat {{ background: var(--card); border: 1px solid var(--border); padding: 5px 10px; border-radius: 6px; }}
  .stat b {{ color: #fff; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 12px; }}
  button.flt {{ background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 6px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; }}
  button.flt.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }}
  select, input[type=number] {{ background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 6px 8px; border-radius: 6px; font-size: 12px; }}
  .count-info {{ margin-left: auto; font-size: 13px; color: var(--muted); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; padding: 10px 24px; font-size: 12px; color: var(--muted); background: #0b1220; border-bottom: 1px solid var(--border); }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
  main {{ padding: 16px 24px 40px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }}
  .card img {{ width: 100%; aspect-ratio: 16 / 9; object-fit: cover; cursor: zoom-in; display: block; background: #000; }}
  .meta {{ padding: 10px 12px; font-size: 12px; display: flex; flex-direction: column; gap: 6px; }}
  .meta-head {{ display: flex; justify-content: space-between; align-items: center; font-weight: 600; }}
  .meta-sub {{ color: var(--muted); }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .b {{ padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; background: #0f172a; border: 1px solid var(--border); }}
  .b-bg {{ color: #fca5a5; border-color: var(--bg-fp); }}
  .b-loc {{ color: #fdba74; border-color: var(--loc); }}
  .b-cls {{ color: #f5d0fe; border-color: var(--cls); }}
  .b-dup {{ color: #d8b4fe; border-color: var(--dup); }}
  .b-fn {{ color: #fde047; border-color: var(--fn); }}
  .conf-line {{ font-size: 11px; color: #f5d0fe; }}
  /* Lightbox */
  #lb {{ position: fixed; inset: 0; background: rgba(0,0,0,0.92); display: none; flex-direction: column; align-items: center; justify-content: center; z-index: 100; padding: 16px; }}
  #lb.open {{ display: flex; }}
  #lb img {{ max-width: 96vw; max-height: 82vh; border: 1px solid #475569; }}
  #lb-bar {{ margin-top: 10px; color: #f8fafc; font-size: 13px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: center; }}
  #lb-bar button {{ background: #334155; color: #fff; border: none; padding: 6px 12px; border-radius: 5px; cursor: pointer; }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <h1>{run_tag} <span style="color:var(--muted);font-weight:400;">({seq_name} · {summary.get("resolution","")})</span></h1>
    <a class="back" href="../index.html">← Xem tất cả cấu hình</a>
  </div>
  <div class="stats">
    <div class="stat">Snapshots: <b>{total} / {summary["num_frames"]} frame</b></div>
    <div class="stat">GT Card: <b>{summary["gt_object_cardinality_total"]}</b> (TB {summary["gt_object_cardinality_avg_per_frame"]}/fr)</div>
    <div class="stat">Pred: <b>{summary["pred_cardinality_total"]}</b> (MAE {summary["cardinality_mae_per_frame"]}/fr)</div>
    <div class="stat">TP: <b>{summary["tp"]}</b> · FP: <b>{summary["fp"]}</b> · FN: <b>{summary["fn"]}</b></div>
    <div class="stat">Mean IoU: <b>{summary["mean_iou_tp"]:.3f}</b> · F1: <b>{summary["f1_score"]:.3f}</b> · mAP@50: <b>{summary["map50"]*100:.1f}%</b></div>
    <div class="stat">Recall nhỏ (&lt;32×32): <b>{summary["small_object_recall"]*100:.1f}%</b></div>
    <div class="stat">FPS_det: <b>{summary["fps_det"]}</b> · FPS_e2e: <b>{summary["fps_e2e"]}</b></div>
  </div>
  <div class="controls">
    <button class="flt active" data-f="all">Tất cả ({total})</button>
    <button class="flt" data-f="fp_bg">Có FP_BG ({cnt_bg})</button>
    <button class="flt" data-f="fp_loc">Có FP_LOC ({cnt_loc})</button>
    <button class="flt" data-f="fp_cls">Có FP_CLS ({cnt_cls})</button>
    <button class="flt" data-f="fp_dup">Có FP_DUP ({cnt_dup})</button>
    <button class="flt" data-f="fn_small">Có FN nhỏ ({cnt_fn_s})</button>
    <button class="flt" data-f="fn_medium">Có FN vừa ({cnt_fn_m})</button>
    <button class="flt" data-f="fn_large">Có FN lớn ({cnt_fn_l})</button>
    <button class="flt" data-f="low_f1">F1 &lt; 0.50 ({cnt_low_f1})</button>
    <select id="sortSel" title="Sắp xếp">
      <option value="frame_asc">Sắp xếp: Frame # tăng dần</option>
      <option value="err_desc">Tổng lỗi (FP+FN) giảm dần</option>
      <option value="fp_desc">FP giảm dần</option>
      <option value="fn_desc">FN giảm dần</option>
      <option value="fp_bg_desc">FP_BG giảm dần</option>
      <option value="fp_loc_desc">FP_LOC giảm dần</option>
      <option value="fp_cls_desc">FP_CLS giảm dần</option>
      <option value="fn_small_desc">FN nhỏ giảm dần</option>
      <option value="card_desc">Lệch GT Card giảm dần</option>
      <option value="iou_asc">Mean IoU tăng dần (thấp nhất)</option>
      <option value="f1_asc">F1 tăng dần (thấp nhất)</option>
    </select>
    <input id="jumpFrame" type="number" min="1" max="{summary["num_frames"]}" placeholder="Tìm Frame #">
    <div class="count-info" id="countInfo"></div>
  </div>
</header>
<div class="legend">
  <span><i class="dot" style="background:var(--gt)"></i>GT (khớp)</span>
  <span><i class="dot" style="background:var(--fn)"></i>FN (bỏ sót - nét đứt)</span>
  <span><i class="dot" style="background:var(--tp)"></i>TP (đoán đúng)</span>
  <span><i class="dot" style="background:var(--bg-fp)"></i>FP_BG (báo nhầm / GT thiếu)</span>
  <span><i class="dot" style="background:var(--loc)"></i>FP_LOC (lệch IoU &lt; 0.5)</span>
  <span><i class="dot" style="background:var(--cls)"></i>FP_CLS (nhầm lớp)</span>
  <span><i class="dot" style="background:var(--dup)"></i>FP_DUP (trùng hộp)</span>
  <span style="margin-left:auto;">Bấm vào bất kỳ ảnh nào để phóng to · Dùng phím ← / → để lật frame</span>
</div>
<main>
  <div class="grid" id="grid"></div>
</main>

<div id="lb">
  <img id="lb-img" src="" alt="">
  <div id="lb-bar">
    <button id="prevBtn">← Trước</button>
    <span id="lb-text"></span>
    <button id="nextBtn">Sau →</button>
    <button id="closeBtn">Đóng (Esc)</button>
  </div>
</div>

<script>
const DATA = {data_json};
let activeFilter = "all";
let currentList = [];
let lbIdx = -1;

function matches(r) {{
  const q = document.getElementById("jumpFrame").value.trim();
  if (q && String(r.frame_id) !== q) return false;
  if (activeFilter === "all") return true;
  if (activeFilter === "low_f1") return r.f1_score < 0.50;
  return (r[activeFilter] || 0) > 0;
}}

function sortList(list) {{
  const mode = document.getElementById("sortSel").value;
  return list.slice().sort((a, b) => {{
    if (mode === "frame_asc") return a.frame_id - b.frame_id;
    if (mode === "err_desc") return (b.fp + b.fn) - (a.fp + a.fn) || a.frame_id - b.frame_id;
    if (mode === "fp_desc") return b.fp - a.fp || a.frame_id - b.frame_id;
    if (mode === "fn_desc") return b.fn - a.fn || a.frame_id - b.frame_id;
    if (mode === "fp_bg_desc") return b.fp_bg - a.fp_bg || a.frame_id - b.frame_id;
    if (mode === "fp_loc_desc") return b.fp_loc - a.fp_loc || a.frame_id - b.frame_id;
    if (mode === "fp_cls_desc") return b.fp_cls - a.fp_cls || a.frame_id - b.frame_id;
    if (mode === "fn_small_desc") return b.fn_small - a.fn_small || a.frame_id - b.frame_id;
    if (mode === "card_desc") return b.cardinality_error - a.cardinality_error || a.frame_id - b.frame_id;
    if (mode === "iou_asc") return a.mean_iou - b.mean_iou || a.frame_id - b.frame_id;
    if (mode === "f1_asc") return a.f1_score - b.f1_score || a.frame_id - b.frame_id;
    return 0;
  }});
}}

function render() {{
  currentList = sortList(DATA.filter(matches));
  document.getElementById("countInfo").textContent = `Đang hiển thị ${{currentList.length}} / ${{DATA.length}} ảnh`;
  const grid = document.getElementById("grid");
  const frag = document.createDocumentFragment();
  currentList.forEach((r, idx) => {{
    const card = document.createElement("div");
    card.className = "card";
    const badges = [];
    if (r.fp_bg) badges.push(`<span class="b b-bg">BG:${{r.fp_bg}}</span>`);
    if (r.fp_loc) badges.push(`<span class="b b-loc">LOC:${{r.fp_loc}}</span>`);
    if (r.fp_cls) badges.push(`<span class="b b-cls">CLS:${{r.fp_cls}}</span>`);
    if (r.fp_dup) badges.push(`<span class="b b-dup">DUP:${{r.fp_dup}}</span>`);
    if (r.fn_small) badges.push(`<span class="b b-fn">FN_S:${{r.fn_small}}</span>`);
    if (r.fn_medium) badges.push(`<span class="b b-fn">FN_M:${{r.fn_medium}}</span>`);
    if (r.fn_large) badges.push(`<span class="b b-fn">FN_L:${{r.fn_large}}</span>`);
    const confHtml = r.confusions ? `<div class="conf-line">Nhầm lớp: ${{r.confusions}}</div>` : "";
    card.innerHTML = `
      <img loading="lazy" src="${{r.file}}" alt="${{r.file}}">
      <div class="meta">
        <div class="meta-head">
          <span>Frame #${{String(r.frame_id).padStart(4,"0")}} <span class="meta-sub">(${{r.file}})</span></span>
          <span>F1: ${{r.f1_score.toFixed(3)}} · IoU: ${{r.mean_iou.toFixed(3)}}</span>
        </div>
        <div class="meta-sub">GT Card: <b>${{r.gt_cardinality}}</b> | Pred: <b>${{r.pred_cardinality}}</b> (|Err|: ${{r.cardinality_error}}) | TP: ${{r.tp}} · FP: ${{r.fp}} · FN: ${{r.fn}}</div>
        <div class="badges">${{badges.join("") || '<span class="b">Không có lỗi</span>'}}</div>
        ${{confHtml}}
      </div>`;
    card.querySelector("img").addEventListener("click", () => openLb(idx));
    frag.appendChild(card);
  }});
  grid.innerHTML = "";
  grid.appendChild(frag);
}}

function openLb(idx) {{
  if (idx < 0 || idx >= currentList.length) return;
  lbIdx = idx;
  const r = currentList[idx];
  document.getElementById("lb-img").src = r.file;
  document.getElementById("lb-text").textContent =
    `[${{idx+1}}/${{currentList.length}}] ${{r.file}} | GT:${{r.gt_cardinality}} Pred:${{r.pred_cardinality}} | TP:${{r.tp}} FP:${{r.fp}} (BG:${{r.fp_bg}} LOC:${{r.fp_loc}} CLS:${{r.fp_cls}} DUP:${{r.fp_dup}}) FN:${{r.fn}} (S:${{r.fn_small}}) | IoU:${{r.mean_iou.toFixed(3)}} F1:${{r.f1_score.toFixed(3)}}`;
  document.getElementById("lb").classList.add("open");
}}
function closeLb() {{ document.getElementById("lb").classList.remove("open"); }}

document.querySelectorAll("button.flt").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("button.flt").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.f;
    render();
  }});
}});
document.getElementById("sortSel").addEventListener("change", render);
document.getElementById("jumpFrame").addEventListener("input", render);
document.getElementById("prevBtn").addEventListener("click", () => openLb(lbIdx - 1));
document.getElementById("nextBtn").addEventListener("click", () => openLb(lbIdx + 1));
document.getElementById("closeBtn").addEventListener("click", closeLb);
document.getElementById("lb").addEventListener("click", e => {{ if (e.target.id === "lb") closeLb(); }});
document.addEventListener("keydown", e => {{
  if (!document.getElementById("lb").classList.contains("open")) return;
  if (e.key === "Escape") closeLb();
  if (e.key === "ArrowLeft") openLb(lbIdx - 1);
  if (e.key === "ArrowRight") openLb(lbIdx + 1);
}});

render();
</script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")


def _build_master_html(exported_runs: List[tuple[dict, int, float]], out_root: Path) -> None:
    rows_html = []
    for summary, n_imgs, size_mb in exported_runs:
        tag = summary["run_tag"]
        rows_html.append(
            f"""<tr>
              <td><a href="{html.escape(tag)}/index.html"><b>{html.escape(tag)}</b></a></td>
              <td>{n_imgs} / {summary["num_frames"]}</td>
              <td>{size_mb:.1f} MB</td>
              <td>{summary["tp"]}</td>
              <td>{summary["fp"]}</td>
              <td>{summary["fn"]}</td>
              <td>{summary["mean_iou_tp"]:.3f}</td>
              <td>{summary["f1_score"]:.3f}</td>
              <td>{summary["map50"]*100:.1f}%</td>
              <td>{summary["small_object_recall"]*100:.1f}%</td>
              <td>{summary["cardinality_mae_per_frame"]}</td>
              <td>{summary["fps_det"]} / {summary["fps_e2e"]}</td>
            </tr>"""
        )
    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Tổng hợp Snapshots — UAV Video Object Detection</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f172a; color: #f1f5f9; padding: 28px; }}
  h1 {{ margin-top: 0; font-size: 22px; }}
  p {{ color: #94a3b8; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #162032; font-size: 13px; }}
  th, td {{ border: 1px solid #334155; padding: 10px 12px; text-align: center; }}
  th {{ background: #1e293b; color: #e2e8f0; }}
  td:first-child, th:first-child {{ text-align: left; }}
  a {{ color: #38bdf8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
  <h1>Danh sách Snapshot Đánh giá Trực quan (GT vs. YOLO11)</h1>
  <p>Bấm vào từng cấu hình bên dưới để mở đủ toàn bộ ảnh snapshot từng frame, lọc theo từng loại lỗi (FP_BG, FP_LOC, FP_CLS, FP_DUP, FN nhỏ/vừa/lớn) và phóng to kiểm tra.</p>
  <table>
    <thead>
      <tr>
        <th>Cấu hình (run_tag)</th>
        <th>Số ảnh snapshot</th>
        <th>Dung lượng</th>
        <th>TP</th>
        <th>FP</th>
        <th>FN</th>
        <th>Mean IoU</th>
        <th>F1</th>
        <th>mAP@50</th>
        <th>Recall nhỏ</th>
        <th>Card MAE/fr</th>
        <th>FPS_det / FPS_e2e</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    (out_root / "index.html").write_text(doc, encoding="utf-8")


def export_run(
    summary_path: Path,
    dataset_root: Path,
    model_cfg_map: dict,
    output_root: Path,
    step: int,
    jpeg_quality: int,
) -> tuple[dict, int, float]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_tag = summary["run_tag"]
    seq_name = summary["sequence"]
    model_key = summary["model_key"]
    imgsz = int(summary["imgsz"])
    eval_iou = float(summary.get("iou_threshold", 0.50))
    op_conf = float(summary.get("conf_threshold", 0.25))

    ignore_class_ids = model_cfg_map.get(model_key, {}).get("ignore_class_ids", [])

    pred_path = Path(summary["artifacts"]["predictions_json"])
    if not pred_path.is_file():
        raise FileNotFoundError(f"Predictions JSON not found: {pred_path}")
    raw_preds = json.loads(pred_path.read_text(encoding="utf-8"))
    pred_map = {int(item["frame_id"]): item for item in raw_preds}

    csv_path = Path(summary["artifacts"]["per_frame_csv"])
    fps_map = _load_det_fps_map(csv_path)

    seq_dir = dataset_root / "sequences" / seq_name
    ann_file = dataset_root / "annotations" / f"{seq_name}.txt"
    gt_map = load_visdrone_vid_annotations(ann_file)
    frames = list_sequence_frames(seq_dir)

    run_dir = output_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    records: List[dict] = []
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    for i, (fid, img_path) in enumerate(frames):
        if step > 1 and (i % step != 0):
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        p_item = pred_map.get(fid)
        if p_item and p_item["boxes_xyxy"]:
            pred_boxes = np.asarray(p_item["boxes_xyxy"], dtype=np.float32)
            pred_classes = np.asarray(p_item["classes"], dtype=np.int64)
            pred_scores = np.asarray(p_item["scores"], dtype=np.float32)
            # Predictions JSON may hold low-confidence detections (for mAP); draw only the operating point.
            keep = pred_scores >= op_conf
            pred_boxes, pred_classes, pred_scores = pred_boxes[keep], pred_classes[keep], pred_scores[keep]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_classes = np.zeros((0,), dtype=np.int64)
            pred_scores = np.zeros((0,), dtype=np.float32)

        gt = gt_map.get(fid, empty_frame_gt(fid))
        ev = evaluate_frame(
            frame_id=fid,
            pred_boxes=pred_boxes,
            pred_classes=pred_classes,
            pred_scores=pred_scores,
            gt_boxes=gt.boxes,
            gt_classes=gt.classes,
            ignored_regions=gt.ignored_regions,
            iou_threshold=eval_iou,
            ignore_class_ids=ignore_class_ids,
        )

        vis = render_diagnostic_frame(
            frame_bgr=img_bgr,
            gt_boxes=gt.boxes,
            gt_classes=gt.classes,
            pred_boxes=pred_boxes,
            pred_classes=pred_classes,
            pred_scores=pred_scores,
            eval_res=ev,
            class_names=VISDRONE_CLASSES,
            model_label=f"{model_key} ({imgsz}px)",
            fps_det=fps_map.get(fid, 0.0),
            pad_top=True,
        )
        fname = f"frame_{fid:04d}.jpg"
        cv2.imwrite(str(run_dir / fname), vis, encode_params)

        conf_counts = Counter(ev.confusion_pairs)
        conf_str = ", ".join(
            f"{VISDRONE_CLASSES[p]}→{VISDRONE_CLASSES[g]}×{c}"
            for (p, g), c in conf_counts.most_common()
        )
        records.append(
            {
                "file": fname,
                "frame_id": fid,
                "gt_cardinality": ev.gt_cardinality,
                "pred_cardinality": ev.pred_cardinality,
                "cardinality_error": ev.cardinality_error,
                "tp": ev.tp,
                "fp": ev.fp,
                "fn": ev.fn,
                "mean_iou": round(ev.mean_iou, 4),
                "precision": round(ev.precision, 4),
                "recall": round(ev.recall, 4),
                "f1_score": round(ev.f1_score, 4),
                "fp_bg": ev.fp_background,
                "fp_loc": ev.fp_localization,
                "fp_cls": ev.fp_class_confusion,
                "fp_dup": ev.fp_duplicate,
                "fn_small": ev.fn_small,
                "fn_medium": ev.fn_medium,
                "fn_large": ev.fn_large,
                "confusions": conf_str,
            }
        )

    # Save CSV index & interactive HTML
    idx_csv = run_dir / "frames_index.csv"
    if records:
        with idx_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    _build_run_html(summary, records, run_dir / "index.html")
    total_mb = sum(p.stat().st_size for p in run_dir.glob("*.jpg")) / (1024 * 1024)

    # Print exact error-coverage stats
    c_bg = sum(1 for r in records if r["fp_bg"] > 0)
    c_loc = sum(1 for r in records if r["fp_loc"] > 0)
    c_cls = sum(1 for r in records if r["fp_cls"] > 0)
    c_dup = sum(1 for r in records if r["fp_dup"] > 0)
    c_fns = sum(1 for r in records if r["fn_small"] > 0)
    c_fnm = sum(1 for r in records if r["fn_medium"] > 0)
    c_fnl = sum(1 for r in records if r["fn_large"] > 0)
    print(
        f"OK {run_tag}: {len(records)}/{len(frames)} snapshots ({total_mb:.1f} MB) | "
        f"frames with errors -> BG:{c_bg} LOC:{c_loc} CLS:{c_cls} DUP:{c_dup} "
        f"FN_S:{c_fns} FN_M:{c_fnm} FN_L:{c_fnl}"
    )
    return summary, len(records), total_mb


def main() -> None:
    args = parse_args()
    if not args.all and not args.run_tag:
        raise SystemExit("Please specify --run-tag <tag> or --all.")

    cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    model_cfg_map = cfg.get("models", {})

    runs_root = args.runs_root
    if args.all:
        summary_files = sorted(runs_root.glob("*/summary.json"))
    else:
        summary_files = [runs_root / args.run_tag / "summary.json"]

    if not summary_files:
        raise FileNotFoundError(f"No summary.json files found under {runs_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    exported = []
    for sp in summary_files:
        if not sp.is_file():
            raise FileNotFoundError(f"Summary file not found: {sp}")
        exported.append(
            export_run(sp, args.dataset_root, model_cfg_map, args.output_root, args.step, args.jpeg_quality)
        )

    _build_master_html(exported, args.output_root)
    print(f"Master HTML report -> {args.output_root / 'index.html'}")


if __name__ == "__main__":
    main()
