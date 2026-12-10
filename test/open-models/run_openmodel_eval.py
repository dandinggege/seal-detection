#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估 6 个开源模型在生成 PDF 上的印章检测效果。

流程：
1. 读取 generated_pdfs 中每个 PDF 与同名 JSON（印章页号 + 真实位置 GT）
2. 把印章所在页渲染成图片
3. 依次用 6 个开源模型检测印章，取置信度最高的印章框
4. 在渲染图上用蓝色画检测框、红色画 GT 框，保存标注图
5. 每个 PDF 保存一份检测结果 JSON，并与 GT 计算 IoU
6. 汇总每个模型的 mean IoU / IoU≥0.8 准确率

每个模型在独立子进程中运行（避免多个大模型同时占用内存）。

用法：
    python3 run_openmodel_eval.py                    # 跑全部 6 个模型
    python3 run_openmodel_eval.py --limit 3          # 只跑前 3 个 PDF（调试）
    python3 run_openmodel_eval.py --models ooredoo pp_doclayout_s
    python3 run_openmodel_eval.py --model ooredoo    # 单模型直接在本进程运行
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
    parser.add_argument("--pdf-dir", type=Path,
                        default=ROOT / "dataset" / "generated_pdfs",
                        help="PDF 与同名 JSON 所在目录")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="页面渲染分辨率")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个 PDF，0 表示全部")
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
    doc = fitz.open(pdf_path)
    pix = doc[page_num - 1].get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    doc.close()
    return img


def norm_to_pixel(bn, img_w, img_h):
    x1 = (bn["cx"] - bn["w"] / 2) * img_w
    y1 = (bn["cy"] - bn["h"] / 2) * img_h
    x2 = (bn["cx"] + bn["w"] / 2) * img_w
    y2 = (bn["cy"] + bn["h"] / 2) * img_h
    return (int(x1), int(y1), int(x2), int(y2))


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


def draw_annotation(img, det_bbox, gt_bbox, iou_val, title):
    out = img.copy()
    if gt_bbox is not None:
        cv2.rectangle(out, (gt_bbox[0], gt_bbox[1]), (gt_bbox[2], gt_bbox[3]), RED, 3)
        cv2.putText(out, "GT", (gt_bbox[0], max(gt_bbox[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2)
    if det_bbox is not None:
        cv2.rectangle(out, (det_bbox[0], det_bbox[1]), (det_bbox[2], det_bbox[3]), BLUE, 3)
        cv2.putText(out, "DET", (det_bbox[0], max(det_bbox[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLUE, 2)
    cv2.putText(out, f"{title}  IoU={iou_val:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return out


# ------------------------- 单模型评估 -------------------------

def run_single_model(key, args):
    cfg = MODELS[key]
    out_dir = args.out_dir / key
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if args.limit > 0:
        pdfs = pdfs[:args.limit]
    if not pdfs:
        raise SystemExit(f"未在 {args.pdf_dir} 找到 PDF")

    print(f"[{key}] 加载模型 {cfg['title']} ...", flush=True)
    detector = build_detector(key, cfg)

    stat = {"ious": [], "detected": 0, "total": 0, "elapsed_ms": []}
    for pdf_path in pdfs:
        stem = pdf_path.stem
        json_path = pdf_path.with_suffix(".json")
        if not json_path.exists():
            print(f"[{key}] 跳过（缺少标注）：{json_path.name}", flush=True)
            continue
        gt = json.loads(json_path.read_text(encoding="utf-8"))
        page_num = gt["seal"]["page"]

        img = render_page(pdf_path, page_num, args.dpi)
        ih, iw = img.shape[:2]
        gt_bbox = norm_to_pixel(gt["seal"]["bbox_norm"], iw, ih)

        tmp_img = out_dir / f"_{stem}_page.png"
        cv2.imwrite(str(tmp_img), img)

        t0 = time.perf_counter()
        try:
            detects, _ = detector(str(tmp_img), cfg["threshold"])
        except Exception as exc:  # noqa: BLE001
            print(f"[{key}] {stem}.pdf 推理失败：{exc}", flush=True)
            detects = []
        elapsed = (time.perf_counter() - t0) * 1000

        best = max(detects, key=lambda d: d[1]) if detects else None
        det_bbox = None
        if best is not None:
            det_bbox = tuple(int(round(v)) for v in best[2])

        iou_val = calc_iou(det_bbox, gt_bbox)
        stat["ious"].append(round(iou_val, 4))
        stat["total"] += 1
        stat["elapsed_ms"].append(round(elapsed, 1))
        if det_bbox is not None:
            stat["detected"] += 1

        annotated = draw_annotation(img, det_bbox, gt_bbox, iou_val, cfg["title"])
        cv2.imwrite(str(out_dir / f"{stem}.png"), annotated)
        tmp_img.unlink(missing_ok=True)

        rec = {
            "pdf": pdf_path.name,
            "model": cfg["title"],
            "page": page_num,
            "image_size": [iw, ih],
            "det_bbox": list(det_bbox) if det_bbox is not None else None,
            "det_score": round(best[1], 4) if best is not None else None,
            "gt_bbox": list(gt_bbox),
            "iou": round(iou_val, 4),
            "elapsed_ms": round(elapsed, 1),
            "all_detections": [
                {"label": lb, "score": round(sc, 4),
                 "bbox": [round(float(v), 1) for v in bx]}
                for lb, sc, bx in detects
            ],
        }
        (out_dir / f"{stem}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{key}] {stem}.pdf  第{page_num}页  IoU={iou_val:.3f}", flush=True)

    ious = stat["ious"]
    summary = {
        "model": key,
        "title": cfg["title"],
        "threshold": cfg["threshold"],
        "total": stat["total"],
        "detected": stat["detected"],
        "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "acc_iou_0.8": round(sum(1 for v in ious if v >= 0.8) / len(ious), 4) if ious else 0.0,
        "succ_iou_0.8": sum(1 for v in ious if v >= 0.8),
        "mean_elapsed_ms": round(sum(stat["elapsed_ms"]) / len(stat["elapsed_ms"]), 1)
        if stat["elapsed_ms"] else 0.0,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ------------------------- 总调度 -------------------------

def main():
    args = parse_args()
    args.pdf_dir = args.pdf_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.model:  # 子进程模式：只跑一个模型
        summary = run_single_model(args.model, args)
        print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    keys = args.models or list(MODELS)
    summaries = []
    for key in keys:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--model", key,
               "--pdf-dir", str(args.pdf_dir), "--out-dir", str(args.out_dir),
               "--dpi", str(args.dpi)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print(f"\n########## 运行 {MODELS[key]['title']} ##########", flush=True)
        proc = subprocess.run(cmd)
        summary_file = args.out_dir / key / "summary.json"
        if summary_file.exists():
            summaries.append(json.loads(summary_file.read_text(encoding="utf-8")))
        elif proc.returncode != 0:
            print(f"[{key}] 子进程失败，退出码 {proc.returncode}", flush=True)

    if summaries:
        result = {"dpi": args.dpi, "models": {s["model"]: s for s in summaries}}
        (args.out_dir / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n==== 模型印章检测评估（IoU） ====")
        print(f"{'模型':26s} {'mean IoU':>9s} {'IoU>=0.8':>10s} {'检出':>8s} {'耗时ms':>9s}")
        for s in sorted(summaries, key=lambda x: -x["mean_iou"]):
            print(f"{s['title']:26s} {s['mean_iou']:9.4f} "
                  f"{s['acc_iou_0.8']*100:9.1f}% "
                  f"{s['detected']:4d}/{s['total']:<3d} {s['mean_elapsed_ms']:9.0f}")
        print(f"\n结果目录：{args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
