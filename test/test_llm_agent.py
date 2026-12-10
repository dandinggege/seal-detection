#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 generated_pdfs 中的第一个 PDF 试跑 SealDetectAgent。

流程：渲染印章页 -> 调用 VLM Agent 检测 -> 保存结果 JSON / 标注图 / 每轮尝试图
     -> 与 PDF 同名 JSON 中的真实位置计算 IoU

用法：
    python3 test_llm_agent.py                      # 默认取第一个 PDF
    python3 test_llm_agent.py --pdf ../dataset/generated_pdfs/5.pdf --max-attempts 5
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "methods" / "llm"))

from seal_detect_agent import SealDetectAgent  # noqa: E402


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


def norm_to_pixel(bn, w, h):
    return (int((bn["cx"] - bn["w"] / 2) * w), int((bn["cy"] - bn["h"] / 2) * h),
            int((bn["cx"] + bn["w"] / 2) * w), int((bn["cy"] + bn["h"] / 2) * h))


def calc_iou(a, b):
    if not a or not b:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="试跑 VLM 印章检测 Agent")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "dataset" / "generated_pdfs")
    parser.add_argument("--pdf", type=Path, default=None, help="指定 PDF，默认取第一个")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=HERE / "llm_agent_results")
    args = parser.parse_args()

    if args.pdf is None:
        pdfs = sorted(args.pdf_dir.glob("*.pdf"))
        pdf_path = pdfs[0]
    else:
        pdf_path = args.pdf

    gt = json.loads(pdf_path.with_suffix(".json").read_text(encoding="utf-8"))
    page_num = gt["seal"]["page"]

    out_dir = args.out_dir / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    img = render_page(pdf_path, page_num, args.dpi)
    page_path = out_dir / "page.png"
    cv2.imwrite(str(page_path), img)
    h, w = img.shape[:2]
    gt_bbox = norm_to_pixel(gt["seal"]["bbox_norm"], w, h)
    print(f"PDF：{pdf_path.name}  第 {page_num} 页  {w}x{h}  GT={list(gt_bbox)}")

    agent = SealDetectAgent(page_path, max_attempts=args.max_attempts,
                            save_attempts=out_dir / "attempts")
    result = agent.run()

    result["gt_bbox"] = list(gt_bbox)
    result["iou"] = round(calc_iou(result.get("bbox"), gt_bbox), 4)
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 最终对比图：检测=蓝框，GT=红框
    compare = cv2.imread(str(page_path))
    if result.get("bbox"):
        b = result["bbox"]
        cv2.rectangle(compare, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 3)
        cv2.putText(compare, "DET", (b[0], max(b[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.rectangle(compare, (gt_bbox[0], gt_bbox[1]), (gt_bbox[2], gt_bbox[3]), (0, 0, 255), 3)
    cv2.putText(compare, "GT", (gt_bbox[0], max(gt_bbox[1] - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(str(out_dir / "compare.png"), compare)

    print("\n===== Agent 结果 =====")
    print(f"found      : {result['found']}")
    print(f"attempts   : {result['attempts']} / {args.max_attempts}")
    print(f"bbox       : {result['bbox']}")
    print(f"size       : {result['size']}")
    print(f"reason     : {result['reason']}")
    print(f"GT         : {list(gt_bbox)}")
    print(f"IoU        : {result['iou']}")
    print(f"输出目录   : {out_dir}")
    return 0 if result["found"] else 1


if __name__ == "__main__":
    sys.exit(main())
