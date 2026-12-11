#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估 6 个开源模型在三个验证数据集上的印章检测效果。

三个数据集（位于 validation-dataset/ 下）：
1. synthetic-stamped-documents
   - 图片 *.jpg + metadata.jsonl（stamps[].bbox 为像素坐标）
2. Kaggle-StaVer_Stamp-Verification_Dataset
   - 同名 *.png + *.json（stamps[].bbox 为像素坐标）
3. ai-generated_pdfs
   - 同名 *.pdf + *.json（page/x/y/width/height，point 坐标、原点左下）

流程：
1. 读取每个样本的图片（或渲染 PDF 印章所在页）与 GT 框
2. 依次用模型检测，取所有印章框
3. 与 GT 框计算 best-match IoU，画标注图、写检测结果 JSON
4. 统计每个样本的处理耗时（elapsed_ms），写入结果与汇总

每个模型在独立子进程中运行（避免多个大模型同时占用内存）。

用法：
    python3 run_openmodel_eval.py                     # 跑全部 6 个模型 × 3 个数据集
    python3 run_openmodel_eval.py --limit 3           # 每个数据集只跑前 3 个样本（调试）
    python3 run_openmodel_eval.py --models ooredoo    # 只跑指定模型
    python3 run_openmodel_eval.py --model ooredoo     # 单模型直接在本进程运行
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_ROOT = ROOT / "open_models"
VAL_DIR = ROOT / "validation-dataset"

BLUE = (255, 0, 0)  # BGR，检测框
RED = (0, 0, 255)   # BGR，GT 框

MODELS = {
    "ooredoo": {
        "kind": "ooredoo",
        "title": "Ooredoo Stamp Detection",
        "dir": "ooredoo-stamp-detection",
        "threshold": 0.5,
    },
    "bluecopa": {
        "kind": "bluecopa",
        "title": "BlueCopa RF-DETR",
        "dir": "bluecopa-rf-detr-stamp-signature-detector",
        "threshold": 0.3,
        "shape": 1120,
        "seal_class_id": 1,
    },
    "pp_doclayout_s": {
        "kind": "paddle", "paddle_name": "PP-DocLayout-S",
        "title": "PP-DocLayout-S", "dir": "PP-DocLayout-S", "threshold": 0.5,
    },
    "pp_doclayout_m": {
        "kind": "paddle", "paddle_name": "PP-DocLayout-M",
        "title": "PP-DocLayout-M", "dir": "PP-DocLayout-M", "threshold": 0.5,
    },
    "pp_doclayout_plus_l": {
        "kind": "paddle", "paddle_name": "PP-DocLayout_plus-L",
        "title": "PP-DocLayout_plus-L", "dir": "PP-DocLayout_plus-L", "threshold": 0.5,
    },
    "pp_doclayout_v3": {
        "kind": "paddle", "paddle_name": "PP-DocLayoutV3",
        "title": "PP-DocLayoutV3", "dir": "PP-DocLayoutV3", "threshold": 0.5,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="评估 6 个开源印章模型的检测效果")
    parser.add_argument("--data-root", type=Path, default=VAL_DIR,
                        help="验证数据集根目录（默认 validation-dataset）")
    parser.add_argument("--datasets", type=str, default="all",
                        help="逗号分隔的数据集名，或 all")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="PDF 页面渲染分辨率")
    parser.add_argument("--limit", type=int, default=0, help="每个数据集只处理前 N 个样本，0 表示全部")
    parser.add_argument("--models", nargs="*", choices=list(MODELS), default=None,
                        help="只跑指定模型，默认全部")
    parser.add_argument("--model", choices=list(MODELS), default=None,
                        help="内部使用：在本进程中只跑单个模型")
    return parser.parse_args()


# ------------------------- 模型加载与推理 -------------------------

class OoredooDetector:
    def __init__(self, cfg):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        path = str(MODEL_ROOT / cfg["dir"])
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(
            path, local_files_only=True).eval()

    def __call__(self, image_path, threshold):
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs, threshold=threshold,
            target_sizes=self.torch.tensor([img.size[::-1]]))[0]
        detects = []
        for score, label_id, box in zip(res["scores"], res["labels"], res["boxes"]):
            label = self.model.config.id2label.get(int(label_id), str(int(label_id)))
            detects.append((label, float(score), [float(v) for v in box]))
        return detects, img.size


class BluecopaDetector:
    def __init__(self, cfg):
        import os

        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        from rfdetr import from_checkpoint

        self.cfg = cfg
        self.model = from_checkpoint(
            str(MODEL_ROOT / cfg["dir"] / "checkpoint_best_ema.pth"), num_classes=3)

    def __call__(self, image_path, threshold):
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        shape = self.cfg.get("shape") or 0
        det = self.model.predict(img, threshold=threshold,
                                 shape=(shape, shape) if shape else None)
        detects = []
        for box, score, cls_id in zip(det.xyxy, det.confidence, det.class_id):
            cls_id = int(cls_id)
            if cls_id != self.cfg["seal_class_id"]:
                continue
            detects.append((f"class_{cls_id}", float(score), [float(v) for v in box]))
        return detects, img.size


class PaddleDetector:
    def __init__(self, cfg):
        import os

        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddlex import create_model

        self.model = create_model(model_name=cfg["paddle_name"],
                                  model_dir=str(MODEL_ROOT / cfg["dir"]))

    def __call__(self, image_path, threshold):
        from PIL import Image

        results = list(self.model.predict(str(image_path)))
        boxes = results[0].json["res"]["boxes"]
        detects = []
        for b in boxes:
            if b["label"] != "seal":
                continue
            score = float(b["score"])
            if score < threshold:
                continue
            detects.append(("seal", score, [float(v) for v in b["coordinate"]]))
        return detects, Image.open(image_path).size


def build_detector(key, cfg):
    kind = cfg["kind"]
    if kind == "ooredoo":
        return OoredooDetector(cfg)
    if kind == "bluecopa":
        return BluecopaDetector(cfg)
    return PaddleDetector(cfg)


# ------------------------- 工具函数 -------------------------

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
    """把 bbox 裁剪到图像范围内；无效返回 None。"""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), iw - 1))
    y1 = max(0, min(int(y1), ih - 1))
    x2 = max(0, min(int(x2), iw - 1))
    y2 = max(0, min(int(y2), ih - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def calc_iou(a, b):
    if a is None or b is None:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_iou(det_bboxes, gt_bboxes):
    """检测框与 GT 框之间的最佳匹配 IoU。"""
    if not det_bboxes or not gt_bboxes:
        return 0.0
    return max(calc_iou(d, g) for d in det_bboxes for g in gt_bboxes)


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


# ------------------------- 三个数据集加载器 -------------------------

def load_synthetic(data_dir, dpi):
    """synthetic-stamped-documents：jpg + metadata.jsonl。"""
    meta = [json.loads(l) for l in (data_dir / "metadata.jsonl").read_text().splitlines() if l.strip()]
    for rec in meta:
        img = cv2.imread(str(data_dir / rec["file_name"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(s["bbox"], iw, ih) for s in rec["stamps"]) if b is not None]
        yield rec["file_name"], img, gt_bboxes


def load_kaggle(data_dir, dpi):
    """Kaggle：同名 png + json。"""
    for jf in sorted(data_dir.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = cv2.imread(str(data_dir / rec["image"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(s["bbox"], iw, ih) for s in rec["stamps"]) if b is not None]
        yield jf.stem, img, gt_bboxes


def load_ai_pdfs(data_dir, dpi):
    """ai-generated_pdfs：同名 pdf + json。"""
    for pf in sorted(data_dir.glob("*.pdf")):
        jf = pf.with_suffix(".json")
        if not jf.exists():
            continue
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = render_page(pf, rec["page"], dpi)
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


# ------------------------- 单模型评估 -------------------------

def run_single_model(key, args):
    cfg = MODELS[key]
    if args.datasets == "all":
        datasets = list(LOADERS.keys())
    else:
        datasets = [d for d in args.datasets.split(",") if d]
        for d in datasets:
            if d not in LOADERS:
                raise SystemExit(f"未知数据集：{d}，可选：{list(LOADERS.keys())}")

    print(f"[{key}] 加载模型 {cfg['title']} ...", flush=True)
    detector = build_detector(key, cfg)

    all_summaries = {}
    for ds_name in datasets:
        data_dir = args.data_root / ds_name
        if not data_dir.exists():
            print(f"[{key}] 跳过：目录不存在 {data_dir}", flush=True)
            continue

        ds_out = args.out_dir / ds_name / key
        ds_out.mkdir(parents=True, exist_ok=True)

        import itertools
        loader = LOADERS[ds_name](data_dir, args.dpi)
        if args.limit > 0:
            loader = itertools.islice(loader, args.limit)

        stat = {"ious": [], "detected": 0, "total": 0, "elapsed_ms": []}

        print(f"\n[{key}] ===== 数据集 {ds_name} =====", flush=True)
        for sid, img, gt_bboxes in loader:
            ih, iw = img.shape[:2]

            # 写临时图片供模型读取
            tmp_img = ds_out / f"_{sid}.png"
            cv2.imwrite(str(tmp_img), img)

            t0 = time.perf_counter()
            try:
                detects, _ = detector(str(tmp_img), cfg["threshold"])
            except Exception as exc:  # noqa: BLE001
                print(f"[{key}] {sid} 推理失败：{exc}", flush=True)
                detects = []
            elapsed = (time.perf_counter() - t0) * 1000
            tmp_img.unlink(missing_ok=True)

            # 所有检测框（threshold 已在模型内过滤），按分数降序
            detects_sorted = sorted(detects, key=lambda d: -d[1])
            det_bboxes = [tuple(int(round(v)) for v in d[2]) for d in detects_sorted]
            det_scores = [round(d[1], 4) for d in detects_sorted]

            iou_val = best_iou(det_bboxes, gt_bboxes)
            stat["ious"].append(round(iou_val, 4))
            stat["total"] += 1
            stat["elapsed_ms"].append(round(elapsed, 1))
            if det_bboxes:
                stat["detected"] += 1

            annotated = draw_annotation(img, det_bboxes, gt_bboxes, iou_val, cfg["title"])
            cv2.imwrite(str(ds_out / f"{sid}.png"), annotated)

            rec = {
                "dataset": ds_name,
                "sample": sid,
                "model": cfg["title"],
                "image_size": [iw, ih],
                "gt_bboxes": [list(b) for b in gt_bboxes],
                "det_bboxes": [list(b) for b in det_bboxes],
                "det_scores": det_scores,
                "best_iou": round(iou_val, 4),
                "elapsed_ms": round(elapsed, 1),
                "all_detections": [
                    {"label": lb, "score": round(sc, 4),
                     "bbox": [round(float(v), 1) for v in bx]}
                    for lb, sc, bx in detects_sorted
                ],
            }
            (ds_out / f"{sid}.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{key}] {ds_name}/{sid}  IoU={iou_val:.3f}  "
                  f"{elapsed:.0f}ms", flush=True)

        ious = stat["ious"]
        elapsed = stat["elapsed_ms"]
        summary = {
            "model": key,
            "title": cfg["title"],
            "dataset": ds_name,
            "threshold": cfg["threshold"],
            "total": stat["total"],
            "detected": stat["detected"],
            "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
            "acc_iou_0.8": round(sum(1 for v in ious if v >= 0.8) / len(ious), 4) if ious else 0.0,
            "succ_iou_0.8": sum(1 for v in ious if v >= 0.8),
            "mean_elapsed_ms": round(sum(elapsed) / len(elapsed), 1) if elapsed else 0.0,
            "min_elapsed_ms": round(min(elapsed), 1) if elapsed else 0.0,
            "max_elapsed_ms": round(max(elapsed), 1) if elapsed else 0.0,
            "total_elapsed_ms": round(sum(elapsed), 1),
        }
        (ds_out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        all_summaries[ds_name] = summary

        print(f"[{key}] {ds_name} 汇总: mean_iou={summary['mean_iou']:.4f} "
              f"acc0.8={summary['acc_iou_0.8']*100:.1f}% "
              f"mean={summary['mean_elapsed_ms']:.0f}ms "
              f"min={summary['min_elapsed_ms']:.0f}ms "
              f"max={summary['max_elapsed_ms']:.0f}ms", flush=True)

    return all_summaries


# ------------------------- 总调度 -------------------------

def main():
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.model:  # 子进程模式：只跑一个模型
        summaries = run_single_model(args.model, args)
        print("SUMMARY " + json.dumps(summaries, ensure_ascii=False), flush=True)
        return 0

    keys = args.models or list(MODELS)
    all_results = {}
    for key in keys:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--model", key,
               "--data-root", str(args.data_root), "--out-dir", str(args.out_dir),
               "--datasets", args.datasets, "--dpi", str(args.dpi)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print(f"\n########## 运行 {MODELS[key]['title']} ##########", flush=True)
        proc = subprocess.run(cmd)
        # 收集该模型各数据集的 summary
        for ds_name in (args.datasets.split(",") if args.datasets != "all" else LOADERS.keys()):
            summary_file = args.out_dir / ds_name / key / "summary.json"
            if summary_file.exists():
                all_results.setdefault(ds_name, {})[key] = json.loads(
                    summary_file.read_text(encoding="utf-8"))
        if proc.returncode != 0:
            print(f"[{key}] 子进程失败，退出码 {proc.returncode}", flush=True)

    if all_results:
        (args.out_dir / "summary.json").write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n==== 模型印章检测评估（按数据集） ====")
        for ds_name, models in all_results.items():
            print(f"\n【{ds_name}】")
            print(f"{'模型':28s} {'mean IoU':>9s} {'IoU>=0.8':>10s} "
                  f"{'检出':>8s} {'均值ms':>8s} {'min':>7s} {'max':>7s}")
            for s in sorted(models.values(), key=lambda x: -x["mean_iou"]):
                print(f"{s['title']:28s} {s['mean_iou']:9.4f} "
                      f"{s['acc_iou_0.8']*100:9.1f}% "
                      f"{s['detected']:4d}/{s['total']:<3d} "
                      f"{s['mean_elapsed_ms']:8.0f} {s['min_elapsed_ms']:7.0f} "
                      f"{s['max_elapsed_ms']:7.0f}")
        print(f"\n结果目录：{args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
