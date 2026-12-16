#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估 python_algorithms 中 20 种印章提取算法在三个验证数据集上的效果。

三个数据集（位于 validation-dataset/ 下）：
1. synthetic-stamped-documents
   - 图片 *.jpg + metadata.jsonl（每行一条记录，stamps[].bbox 为像素坐标）
2. Kaggle-StaVer_Stamp-Verification_Dataset
   - 同名 *.png + *.json（stamps[].bbox 为像素坐标）
3. ai-generated_pdfs
   - 同名 *.pdf + *.json（page/x/y/width/height，point 坐标、原点左下）

对每个数据集、每个样本、每种算法：
1. 运行 detect 得到 mask
2. 从 mask 提取所有连通域外接矩形作为检测框（按面积降序取前 max_det 个）
3. 与 GT 框计算 best-match IoU
4. 保存检测位置 JSON 与标注图（红色 = GT，蓝色 = 检测）

用法：
    python3 run_evaluation.py
    python3 run_evaluation.py --limit 3 --datasets synthetic-stamped-documents
"""

import argparse
import importlib
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ALGO_DIR = ROOT / "methods" / "py_algorithms"
VAL_DIR = ROOT / "validation-dataset"
SEAL_DIR = ROOT / "dataset" / "ai-generate-seal-pdfs" / "seal-for-pdf"
sys.path.insert(0, str(ALGO_DIR))
import postprocess  # noqa: E402  (methods/py_algorithms/postprocess.py)

# 20 种算法模块名；MATCH_ALGOS 需要模板图
ALGOS = [
    "hsv_red", "hsv_blue", "hsv_multi", "rgb_threshold", "lab_color",
    "gray_threshold", "adaptive_threshold", "otsu", "connected_components",
    "contour_detection", "hough_circle", "hough_ellipse", "hough_line",
    "polygon_approx", "morphological", "watershed", "grabcut",
    "template_matching", "orb", "sift",
]
MATCH_ALGOS = {"template_matching", "orb", "sift"}

# 全局处理类算法在全分辨率大图上极慢，评估时对输入降采样，
# detect 后再把 mask 最近邻上采样回原尺寸，结果框仍在原图坐标系。
DOWNSCALE = {"grabcut": 500, "hough_circle": 800, "connected_components": 800}

BLUE = (255, 0, 0)   # BGR，检测框
RED = (0, 0, 255)    # BGR，GT 框


def parse_args():
    parser = argparse.ArgumentParser(description="评估 20 种印章提取算法（三个验证数据集）")
    parser.add_argument("--datasets", type=str, default="all",
                        help="逗号分隔的数据集名，或 all")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="PDF 页面渲染分辨率")
    parser.add_argument("--min-area", type=int, default=100,
                        help="忽略检测 mask 中小于该像素面积的连通域")
    parser.add_argument("--max-det", type=int, default=5,
                        help="每个样本最多记录的检测框数量")
    parser.add_argument("--limit", type=int, default=0, help="每个数据集只处理前 N 个样本，0 表示全部")
    parser.add_argument("--postprocess", action="store_true",
                        help="启用按算法分别配置的后处理（methods/py_algorithms/postprocess.py）")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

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


def mask_to_bboxes(mask, min_area, max_det):
    """从 mask 提取连通域外接矩形，按面积降序取前 max_det 个。"""
    mask = np.uint8(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((int(x), int(y), int(x + w), int(y + h)))
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:max_det]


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
    """计算两个 (x1, y1, x2, y2) 框的 IoU。"""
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


def draw_annotation(img, det_bboxes, gt_bboxes, iou_val, algo_name):
    """在图上画红色 GT 框、蓝色检测框，并标注算法名与 IoU。"""
    out = img.copy()
    for g in gt_bboxes:
        cv2.rectangle(out, (g[0], g[1]), (g[2], g[3]), RED, 3)
        cv2.putText(out, "GT", (g[0], max(g[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)
    for d in det_bboxes:
        cv2.rectangle(out, (d[0], d[1]), (d[2], d[3]), BLUE, 3)
        cv2.putText(out, "DET", (d[0], max(d[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLUE, 2)
    cv2.putText(out, f"{algo_name}  IoU={iou_val:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return out


def run_algo(name, img, template):
    """调用算法模块的 detect，返回 mask。

    对 DOWNSCALE 中的慢算法，先把大图降采样、detect 后再上采样回原尺寸。
    """
    mod = importlib.import_module(name)
    if name in MATCH_ALGOS:
        return mod.detect(img, template)
    max_dim = DOWNSCALE.get(name)
    if max_dim:
        h, w = img.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            small = cv2.resize(img, (int(w * scale), int(h * scale)))
            mask = mod.detect(small)
            return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mod.detect(img)


def crop_template(img, gt_bboxes):
    """从第一个 GT 框裁剪模板（用于没有独立模板图的数据集）。"""
    if not gt_bboxes:
        return None
    ih, iw = img.shape[:2]
    b = clamp_bbox(gt_bboxes[0], iw, ih)
    if b is None:
        return None
    return img[b[1]:b[3], b[0]:b[2]].copy()


# ---------------------------------------------------------------------------
# 三个数据集加载器：每个样本 -> (id, img, gt_bboxes, template, source)
# ---------------------------------------------------------------------------

def load_synthetic(data_dir, dpi):
    """synthetic-stamped-documents：jpg + metadata.jsonl。"""
    meta = [json.loads(l) for l in (data_dir / "metadata.jsonl").read_text().splitlines() if l.strip()]
    for rec in meta:
        img = cv2.imread(str(data_dir / rec["file_name"]))
        if img is None:
            continue
        gt_bboxes = [s["bbox"] for s in rec["stamps"]]
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(b, iw, ih) for b in gt_bboxes) if b is not None]
        template = crop_template(img, gt_bboxes)
        yield rec["file_name"], img, gt_bboxes, template, rec["file_name"]


def load_kaggle(data_dir, dpi):
    """Kaggle：同名 png + json。"""
    for jf in sorted(data_dir.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = cv2.imread(str(data_dir / rec["image"]))
        if img is None:
            continue
        gt_bboxes = [s["bbox"] for s in rec["stamps"]]
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(b, iw, ih) for b in gt_bboxes) if b is not None]
        template = crop_template(img, gt_bboxes)
        yield jf.stem, img, gt_bboxes, template, rec["image"]


def load_ai_pdfs(data_dir, dpi):
    """ai-generated_pdfs：同名 pdf + json。"""
    for pf in sorted(data_dir.glob("*.pdf")):
        jf = pf.with_suffix(".json")
        if not jf.exists():
            continue
        rec = json.loads(jf.read_text(encoding="utf-8"))
        page_num = rec["page"]
        img = render_page(pf, page_num, dpi)
        ih, iw = img.shape[:2]

        # point 坐标（原点左下）转像素（原点左上）
        page_w, page_h = rec["coordinate"]["page_size"]
        sx, sy = iw / page_w, ih / page_h
        cx = (rec["x"] + rec["width"] / 2) * sx
        cy = (page_h - (rec["y"] + rec["height"] / 2)) * sy
        w, h = rec["width"] * sx, rec["height"] * sy
        gt_bboxes = [[int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]]
        gt_bboxes = [b for b in (clamp_bbox(b, iw, ih) for b in gt_bboxes) if b is not None]

        seal_image = rec.get("seal_image")
        template = cv2.imread(str(SEAL_DIR / seal_image)) if seal_image else None
        yield pf.stem, img, gt_bboxes, template, pf.name


LOADERS = {
    "synthetic-stamped-documents": load_synthetic,
    "Kaggle-StaVer_Stamp-Verification_Dataset": load_kaggle,
    "ai-generated_pdfs": load_ai_pdfs,
}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.datasets == "all":
        datasets = list(LOADERS.keys())
    else:
        datasets = [d for d in args.datasets.split(",") if d]
        for d in datasets:
            if d not in LOADERS:
                raise SystemExit(f"未知数据集：{d}，可选：{list(LOADERS.keys())}")

    print(f"数据集：{datasets}")
    print(f"算法：{len(ALGOS)} 种，输出目录：{args.out_dir}")

    global_summary = {"datasets": {}}

    for ds_name in datasets:
        data_dir = VAL_DIR / ds_name
        if not data_dir.exists():
            print(f"[跳过] 目录不存在：{data_dir}")
            continue

        ds_out = args.out_dir / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)

        # 流式迭代样本（不一次性加载到内存）；limit>0 时只取前 N 个
        loader = LOADERS[ds_name](data_dir, args.dpi)
        if args.limit > 0:
            loader = itertools.islice(loader, args.limit)

        ds_summary = {"total_samples": 0, "algorithms": {}}
        for algo in ALGOS:
            ds_summary["algorithms"][algo] = {"ious": [], "detected": 0}

        print(f"\n===== 数据集 {ds_name} =====")

        count = 0
        for sid, img, gt_bboxes, template, source in loader:
            count += 1
            ih, iw = img.shape[:2]
            for algo in ALGOS:
                algo_dir = ds_out / algo
                algo_dir.mkdir(parents=True, exist_ok=True)

                try:
                    if algo in MATCH_ALGOS and template is None:
                        det_bboxes = []
                    else:
                        mask = run_algo(algo, img, template)
                        if args.postprocess:
                            mask = postprocess.postprocess(algo, mask, img)
                        det_bboxes = mask_to_bboxes(mask, args.min_area, args.max_det)
                except Exception as exc:  # noqa: BLE001
                    print(f"[错误] {ds_name}/{sid} / {algo}: {exc}")
                    continue

                iou_val = best_iou(det_bboxes, gt_bboxes)
                ds_summary["algorithms"][algo]["ious"].append(round(iou_val, 4))
                if det_bboxes:
                    ds_summary["algorithms"][algo]["detected"] += 1

                # 检测位置 JSON
                rec = {
                    "dataset": ds_name,
                    "sample": sid,
                    "source_file": source,
                    "image_size": [iw, ih],
                    "gt_bboxes": [list(b) for b in gt_bboxes],
                    "det_bboxes": [list(b) for b in det_bboxes],
                    "best_iou": round(iou_val, 4),
                }
                (algo_dir / f"{sid}.json").write_text(
                    json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

                # 标注图
                annotated = draw_annotation(img, det_bboxes, gt_bboxes, iou_val, algo)
                cv2.imwrite(str(algo_dir / f"{sid}.png"), annotated)

            print(f"[完成] {sid}（{iw}x{ih}，GT {len(gt_bboxes)} 个）")

        # 数据集汇总
        ds_summary["total_samples"] = count
        for algo, stat in ds_summary["algorithms"].items():
            ious = stat["ious"]
            stat["mean_iou"] = round(sum(ious) / len(ious), 4) if ious else 0.0
            stat["total"] = len(ious)
        (ds_out / "summary.json").write_text(
            json.dumps(ds_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        global_summary["datasets"][ds_name] = ds_summary

        print(f"\n==== {ds_name} IoU 汇总（mean） ====")
        for algo, stat in sorted(ds_summary["algorithms"].items(),
                                 key=lambda kv: -kv[1]["mean_iou"]):
            print(f"{algo:22s}  mean_iou={stat['mean_iou']:.4f}  "
                  f"detected={stat['detected']}/{stat['total']}")

    (args.out_dir / "summary.json").write_text(
        json.dumps(global_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全局汇总已写入：{args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
