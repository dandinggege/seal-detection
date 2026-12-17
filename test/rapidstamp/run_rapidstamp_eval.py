#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估开源项目 RapidStamp 在三个验证数据集上的印章检测效果。

三个数据集（位于 validation-dataset/ 下）：
1. synthetic-stamped-documents
   - 图片 *.jpg + metadata.jsonl（stamps[].bbox 为像素坐标）
2. Kaggle-StaVer_Stamp-Verification_Dataset
   - 同名 *.png + *.json（stamps[].bbox 为像素坐标）
3. ai-generated_pdfs
   - 同名 *.pdf + *.json（page/x/y/width/height，point 坐标、原点左下）

评价口径与 test/open-models 保持一致：
- 检测框与所有 GT 框两两算 IoU 取最大值（best-match）
- acc@x = 该样本 best IoU >= x 的占比
- 额外统计 GT 召回率@0.5 与检测精确率@0.5

用法：
    /opt/miniconda3/bin/python run_rapidstamp_eval.py
    /opt/miniconda3/bin/python run_rapidstamp_eval.py --limit 3
    /opt/miniconda3/bin/python run_rapidstamp_eval.py --datasets ai-generated_pdfs
    /opt/miniconda3/bin/python run_rapidstamp_eval.py --score-thresh 0.15 --out-dir results_thresh015
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_ROOT = ROOT / "open_models"
RS_ROOT = ROOT / "open-projects" / "RapidStamp"
VAL_DIR = ROOT / "validation-dataset"

BLUE = (255, 0, 0)  # BGR，检测框
RED = (0, 0, 255)   # BGR，GT 框


def parse_args():
    parser = argparse.ArgumentParser(description="评估 RapidStamp 的印章检测效果")
    parser.add_argument("--data-root", type=Path, default=VAL_DIR,
                        help="验证数据集根目录（默认 validation-dataset）")
    parser.add_argument("--datasets", type=str, default="all",
                        help="逗号分隔的数据集名，或 all")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="PDF 页面渲染分辨率")
    parser.add_argument("--limit", type=int, default=0,
                        help="每个数据集只处理前 N 个样本，0 表示全部")
    parser.add_argument("--score-thresh", type=float, default=0.25,
                        help="检测置信度阈值（默认 0.25，与模型发布默认一致）")
    parser.add_argument("--save-images", action="store_true",
                        help="保存标注图和每样本 JSON（默认只保存 JSON）")
    parser.add_argument("--model-dir", type=Path,
                        default=RS_ROOT / "models", help="RapidStamp 模型目录")
    return parser.parse_args()


# ------------------------- 数据集加载器 -------------------------

def render_page(pdf_path, page_num, dpi):
    """把 PDF 指定页渲染为 BGR ndarray。"""
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    doc.close()
    return img


def clamp_bbox(bbox, iw, ih):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), iw - 1))
    y1 = max(0, min(int(y1), ih - 1))
    x2 = max(0, min(int(x2), iw - 1))
    y2 = max(0, min(int(y2), ih - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def load_synthetic(data_dir, args):
    meta = [json.loads(l) for l in (data_dir / "metadata.jsonl").read_text().splitlines() if l.strip()]
    for rec in meta:
        img = cv2.imread(str(data_dir / rec["file_name"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(s["bbox"], iw, ih) for s in rec["stamps"]) if b is not None]
        yield rec["file_name"], img, gt_bboxes


def load_kaggle(data_dir, args):
    for jf in sorted(data_dir.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = cv2.imread(str(data_dir / rec["image"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(s["bbox"], iw, ih) for s in rec["stamps"]) if b is not None]
        yield jf.stem, img, gt_bboxes


def load_ai_pdfs(data_dir, args):
    for pf in sorted(data_dir.glob("*.pdf")):
        jf = pf.with_suffix(".json")
        if not jf.exists():
            continue
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = render_page(pf, rec["page"], args.dpi)
        ih, iw = img.shape[:2]
        page_w, page_h = rec["coordinate"]["page_size"]
        sx, sy = iw / page_w, ih / page_h
        cx = (rec["x"] + rec["width"] / 2) * sx
        cy = (page_h - (rec["y"] + rec["height"] / 2)) * sy
        w, h = rec["width"] * sx, rec["height"] * sy
        gt_bboxes = [[int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]]
        gt_bboxes = [b for b in (clamp_bbox(b, iw, ih) for b in gt_bboxes) if b is not None]
        yield pf.stem, img, gt_bboxes


LOADERS = {
    "synthetic-stamped-documents": load_synthetic,
    "Kaggle-StaVer_Stamp-Verification_Dataset": load_kaggle,
    "ai-generated_pdfs": load_ai_pdfs,
}


# ------------------------- 指标 -------------------------

def calc_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_iou(det_bboxes, gt_bboxes):
    if not det_bboxes or not gt_bboxes:
        return 0.0
    return max(calc_iou(d, g) for d in det_bboxes for g in gt_bboxes)


def gt_recall(det_bboxes, gt_bboxes, thresh=0.5):
    if not gt_bboxes:
        return 0.0
    hit = sum(1 for g in gt_bboxes if any(calc_iou(d, g) >= thresh for d in det_bboxes))
    return hit / len(gt_bboxes)


def det_precision(det_bboxes, gt_bboxes, thresh=0.5):
    if not det_bboxes:
        return 0.0
    tp = sum(1 for d in det_bboxes if any(calc_iou(d, g) >= thresh for g in gt_bboxes))
    return tp / len(det_bboxes)


def draw_annotation(img, det_bboxes, gt_bboxes, iou_val, title):
    out = img.copy()
    for g in gt_bboxes:
        cv2.rectangle(out, (g[0], g[1]), (g[2], g[3]), RED, 3)
        cv2.putText(out, "GT", (g[0], max(g[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)
    for d in det_bboxes:
        cv2.rectangle(out, (d[0], d[1]), (d[2], d[3]), BLUE, 3)
        cv2.putText(out, "DET", (d[0], max(d[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLUE, 2)
    cv2.putText(out, f"{title}  IoU={iou_val:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return out


def main():
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir = args.model_dir.resolve()

    sys.path.insert(0, str(RS_ROOT / "python" / "src"))
    from rapidstamp import RapidStamp  # noqa: E402

    datasets = list(LOADERS) if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    for d in datasets:
        if d not in LOADERS:
            raise SystemExit(f"未知数据集：{d}，可选：{list(LOADERS)}")

    print(f"[rapidstamp] 加载模型 {args.model_dir} ...", flush=True)
    detector = RapidStamp(model_dir=args.model_dir, score_thresh=args.score_thresh)

    all_summaries = {}
    for ds_name in datasets:
        data_dir = args.data_root / ds_name
        if not data_dir.exists():
            print(f"[rapidstamp] 跳过：目录不存在 {data_dir}", flush=True)
            continue

        ds_out = args.out_dir / ds_name / "rapidstamp"
        ds_out.mkdir(parents=True, exist_ok=True)

        import itertools
        loader = LOADERS[ds_name](data_dir, args)
        if args.limit > 0:
            loader = itertools.islice(loader, args.limit)

        predictions = []
        ious = []
        elapsed_ms = []
        detected = 0
        gt_total = gt_hit = det_total = det_tp = 0

        print(f"\n[rapidstamp] ===== 数据集 {ds_name} =====", flush=True)
        for sid, img, gt_bboxes in loader:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            try:
                seals = detector(rgb)
            except Exception as exc:  # noqa: BLE001
                print(f"[rapidstamp] {sid} 推理失败：{exc}", flush=True)
                seals = []
            elapsed = (time.perf_counter() - t0) * 1000

            seals_sorted = sorted(seals, key=lambda s: -s.score)
            det_bboxes = [[int(round(s.x1)), int(round(s.y1)),
                           int(round(s.x2)), int(round(s.y2))] for s in seals_sorted]
            det_scores = [round(float(s.score), 4) for s in seals_sorted]

            iou_val = best_iou(det_bboxes, gt_bboxes)
            ious.append(round(iou_val, 4))
            elapsed_ms.append(round(elapsed, 1))
            if det_bboxes:
                detected += 1
            gt_total += len(gt_bboxes)
            det_total += len(det_bboxes)
            if gt_bboxes:
                gt_hit += sum(1 for g in gt_bboxes
                              if any(calc_iou(d, g) >= 0.5 for d in det_bboxes))
            if det_bboxes:
                det_tp += sum(1 for d in det_bboxes
                              if any(calc_iou(d, g) >= 0.5 for g in gt_bboxes))

            rec = {
                "dataset": ds_name,
                "sample": sid,
                "model": "RapidStamp",
                "threshold": args.score_thresh,
                "image_size": [img.shape[1], img.shape[0]],
                "gt_bboxes": [list(b) for b in gt_bboxes],
                "det_bboxes": det_bboxes,
                "det_scores": det_scores,
                "best_iou": round(iou_val, 4),
                "elapsed_ms": round(elapsed, 1),
                "all_detections": [
                    {"label": s.class_name, "score": round(float(s.score), 4),
                     "bbox": [round(float(s.x1), 1), round(float(s.y1), 1),
                              round(float(s.x2), 1), round(float(s.y2), 1)],
                     "text": s.text, "text_score": round(float(s.text_score), 4)}
                    for s in seals_sorted
                ],
            }
            predictions.append(rec)
            if args.save_images:
                (ds_out / f"{sid}.json").write_text(
                    json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                annotated = draw_annotation(img, det_bboxes, gt_bboxes, iou_val, "RapidStamp")
                cv2.imwrite(str(ds_out / f"{sid}.png"), annotated)
            print(f"[rapidstamp] {ds_name}/{sid}  IoU={iou_val:.3f}  "
                  f"seals={len(det_bboxes)}  {elapsed:.0f}ms", flush=True)

        (ds_out / "predictions.json").write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")

        n = len(ious)
        ious_sorted = sorted(ious)
        median = (ious_sorted[n // 2] if n % 2 else
                  (ious_sorted[n // 2 - 1] + ious_sorted[n // 2]) / 2) if n else 0.0
        summary = {
            "model": "rapidstamp",
            "title": "RapidStamp",
            "dataset": ds_name,
            "threshold": args.score_thresh,
            "total": n,
            "detected": detected,
            "mean_iou": round(sum(ious) / n, 4) if n else 0.0,
            "median_iou": round(median, 4),
            "acc_iou_0.6": round(sum(1 for v in ious if v >= 0.6) / n, 4) if n else 0.0,
            "acc_iou_0.8": round(sum(1 for v in ious if v >= 0.8) / n, 4) if n else 0.0,
            "acc_iou_0.9": round(sum(1 for v in ious if v >= 0.9) / n, 4) if n else 0.0,
            "succ_iou_0.6": sum(1 for v in ious if v >= 0.6),
            "succ_iou_0.8": sum(1 for v in ious if v >= 0.8),
            "succ_iou_0.9": sum(1 for v in ious if v >= 0.9),
            "gt_total": gt_total,
            "gt_hit": gt_hit,
            "gt_recall_iou_0.5": round(gt_hit / gt_total, 4) if gt_total else 0.0,
            "det_total": det_total,
            "det_tp": det_tp,
            "precision_iou_0.5": round(det_tp / det_total, 4) if det_total else 0.0,
            "mean_elapsed_ms": round(sum(elapsed_ms) / n, 1) if n else 0.0,
            "min_elapsed_ms": round(min(elapsed_ms), 1) if elapsed_ms else 0.0,
            "max_elapsed_ms": round(max(elapsed_ms), 1) if elapsed_ms else 0.0,
            "total_elapsed_ms": round(sum(elapsed_ms), 1),
        }
        (ds_out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        all_summaries[ds_name] = {"rapidstamp": summary}

        print(f"[rapidstamp] {ds_name} 汇总: mean_iou={summary['mean_iou']:.4f} "
              f"acc0.6={summary['acc_iou_0.6']*100:.1f}% "
              f"acc0.8={summary['acc_iou_0.8']*100:.1f}% "
              f"acc0.9={summary['acc_iou_0.9']*100:.1f}% "
              f"recall0.5={summary['gt_recall_iou_0.5']*100:.1f}% "
              f"prec0.5={summary['precision_iou_0.5']*100:.1f}% "
              f"mean={summary['mean_elapsed_ms']:.0f}ms", flush=True)

    (args.out_dir / "summary.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果目录：{args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
