#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估 python_algorithms 中 20 种印章提取算法在生成 PDF 上的效果。

流程：
1. 读取 generated_pdfs 中的每个 PDF 及同名 JSON（记录印章所在页与位置 GT）
2. 将印章所在页渲染成图片
3. 依次运行 20 种算法提取印章，得到检测框（mask 最大连通域的外接矩形）
4. 在渲染图上用蓝色矩形标注检测位置（红色矩形为 GT），保存标注图
5. 每个 PDF 保存一份检测位置 JSON，并与原 JSON 位置计算 IOU
6. 汇总所有算法的 IOU 统计，写入 summary.json

用法：
    python3 run_evaluation.py
    python3 run_evaluation.py --limit 3 --dpi 150
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ALGO_DIR = HERE.parent / "python_algorithms"
sys.path.insert(0, str(ALGO_DIR))

# 20 种算法模块名；MATCH_ALGOS 需要模板图
ALGOS = [
    "hsv_red", "hsv_blue", "hsv_multi", "rgb_threshold", "lab_color",
    "gray_threshold", "adaptive_threshold", "otsu", "connected_components",
    "contour_detection", "hough_circle", "hough_ellipse", "hough_line",
    "polygon_approx", "morphological", "watershed", "grabcut",
    "template_matching", "orb", "sift",
]
MATCH_ALGOS = {"template_matching", "orb", "sift"}

BLUE = (255, 0, 0)   # BGR，检测框
RED = (0, 0, 255)    # BGR，GT 框


def parse_args():
    parser = argparse.ArgumentParser(description="评估 20 种印章提取算法")
    parser.add_argument("--pdf-dir", type=Path,
                        default=HERE.parent / "dataset" / "generated_pdfs",
                        help="PDF 与 JSON 所在目录")
    parser.add_argument("--seal-dir", type=Path,
                        default=HERE.parent / "dataset" / "seal-for-pdf",
                        help="印章图片目录（匹配类算法用模板）")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="页面渲染分辨率")
    parser.add_argument("--min-area", type=int, default=100,
                        help="忽略检测 mask 中小于该像素面积的连通域")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个 PDF，0 表示全部")
    return parser.parse_args()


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


def mask_to_bbox(mask, min_area):
    """取 mask 中面积最大的连通域的外接矩形；无有效区域返回 None。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < min_area:
        return None
    x, y, w, h = cv2.boundingRect(best)
    return (int(x), int(y), int(x + w), int(y + h))


def norm_to_pixel(bn, img_w, img_h):
    """原 JSON 的 bbox_norm（中心点+宽高，0~1，y 自上而下）转像素 bbox。"""
    x1 = (bn["cx"] - bn["w"] / 2) * img_w
    y1 = (bn["cy"] - bn["h"] / 2) * img_h
    x2 = (bn["cx"] + bn["w"] / 2) * img_w
    y2 = (bn["cy"] + bn["h"] / 2) * img_h
    return (int(x1), int(y1), int(x2), int(y2))


def calc_iou(a, b):
    """计算两个 (x1, y1, x2, y2) 框的 IoU。"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def draw_annotation(img, det_bbox, gt_bbox, iou_val, algo_name):
    """在图上画蓝色检测框、红色 GT 框并标注 IoU。"""
    out = img.copy()
    if gt_bbox is not None:
        cv2.rectangle(out, (gt_bbox[0], gt_bbox[1]), (gt_bbox[2], gt_bbox[3]), RED, 3)
        cv2.putText(out, "GT", (gt_bbox[0], max(gt_bbox[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2)
    if det_bbox is not None:
        cv2.rectangle(out, (det_bbox[0], det_bbox[1]), (det_bbox[2], det_bbox[3]), BLUE, 3)
        cv2.putText(out, "DET", (det_bbox[0], max(det_bbox[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLUE, 2)
    text = f"{algo_name}  IoU={iou_val:.3f}"
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return out


def run_algo(name, img, template):
    """调用算法模块的 detect，返回 mask。"""
    mod = importlib.import_module(name)
    if name in MATCH_ALGOS:
        return mod.detect(img, template)
    return mod.detect(img)


def main():
    args = parse_args()
    args.pdf_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if args.limit > 0:
        pdfs = pdfs[:args.limit]
    if not pdfs:
        raise SystemExit(f"未在 {args.pdf_dir} 找到 PDF")

    summary = {"dpi": args.dpi, "total_pdfs": len(pdfs), "algorithms": {}}

    print(f"共 {len(pdfs)} 个 PDF，{len(ALGOS)} 种算法，输出目录：{args.out_dir}")
    for algo in ALGOS:
        summary["algorithms"][algo] = {"ious": [], "detected": 0}

    for pdf_path in pdfs:
        stem = pdf_path.stem
        json_path = pdf_path.with_suffix(".json")
        if not json_path.exists():
            print(f"[跳过] 缺少标注 JSON：{json_path.name}")
            continue
        gt = json.loads(json_path.read_text(encoding="utf-8"))

        page_num = gt["seal"]["page"]
        img = render_page(pdf_path, page_num, args.dpi)
        ih, iw = img.shape[:2]
        gt_bbox = norm_to_pixel(gt["seal"]["bbox_norm"], iw, ih)

        # 匹配类算法的模板：印章原图
        seal_image = gt.get("seal_image")
        template = cv2.imread(str(args.seal_dir / seal_image)) if seal_image else None

        for algo in ALGOS:
            try:
                mask = run_algo(algo, img, template)
                mask = np.uint8(mask)
                det_bbox = mask_to_bbox(mask, args.min_area)
            except Exception as exc:  # noqa: BLE001
                print(f"[错误] {stem}.pdf / {algo}: {exc}")
                continue

            iou_val = calc_iou(det_bbox, gt_bbox) if det_bbox is not None else 0.0
            summary["algorithms"][algo]["ious"].append(round(iou_val, 4))
            if det_bbox is not None:
                summary["algorithms"][algo]["detected"] += 1

            # 每个算法一个子目录
            algo_dir = args.out_dir / algo
            algo_dir.mkdir(parents=True, exist_ok=True)

            # 标注图
            annotated = draw_annotation(img, det_bbox, gt_bbox, iou_val, algo)
            cv2.imwrite(str(algo_dir / f"{stem}.png"), annotated)

            # 检测位置 JSON
            rec = {
                "pdf": pdf_path.name,
                "page": page_num,
                "image_size": [iw, ih],
                "det_bbox": list(det_bbox) if det_bbox is not None else None,
                "gt_bbox": list(gt_bbox),
                "iou": round(iou_val, 4),
            }
            (algo_dir / f"{stem}.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[完成] {pdf_path.name}（第 {page_num} 页，{iw}x{ih}）")

    # 汇总统计
    for algo, stat in summary["algorithms"].items():
        ious = stat["ious"]
        stat["mean_iou"] = round(sum(ious) / len(ious), 4) if ious else 0.0
        stat["detected"] = stat["detected"]
        stat["total"] = len(ious)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n==== IoU 汇总（mean） ====")
    for algo, stat in sorted(summary["algorithms"].items(),
                             key=lambda kv: -kv[1]["mean_iou"]):
        print(f"{algo:22s}  mean_iou={stat['mean_iou']:.4f}  "
              f"detected={stat['detected']}/{stat['total']}")
    print(f"\n汇总已写入：{args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
