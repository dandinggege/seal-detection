#!/usr/bin/env python3
"""从 StaVer 数据集中提取真实印章图像。

根据 ground-truth-maps 中的掩码，从 scans 扫描图中把印章像素抠出，
裁剪到掩码外接框，输出为 RGBA（透明背景）PNG。

依赖：
    pip install pillow numpy

默认目录结构（脚本位于 staver/ 下）：
    staver/scans/scans/stampDS-XXXXX.png                # 扫描文档
    staver/ground-truth-maps/ground-truth-maps/stampDS-XXXXX-gt.png  # 二值掩码
    staver/extracted_stamps/stampDS-XXXXX.png          # 输出（新建）
"""
import argparse
import os

import numpy as np
from PIL import Image


def extract_stamp(scan_path, gt_path, out_path, padding=0):
    """按掩码从扫描图中抠出印章并保存。

    掩码中印章像素与背景像素为两种值（0 或 255），印章占面积较小，
    这里自动把占比小的一类当作印章前景。
    """
    scan = Image.open(scan_path).convert("RGB")
    gt = Image.open(gt_path).convert("L")

    if scan.size != gt.size:
        raise ValueError(f"扫描图与掩码图尺寸不一致: {scan_path}")

    scan_arr = np.array(scan)
    gt_arr = np.array(gt)

    vals, counts = np.unique(gt_arr, return_counts=True)
    if len(vals) < 2:
        return None
    fg_val = vals[int(np.argmin(counts))]  # 印章是面积较小的一类
    mask = gt_arr == fg_val

    if not mask.any():
        return None

    ys, xs = np.where(mask)
    h, w = mask.shape
    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(w, int(xs.max()) + 1 + padding)
    y1 = min(h, int(ys.max()) + 1 + padding)

    crop_scan = scan_arr[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]

    # 印章像素保留原色，其余背景设为透明
    alpha = (crop_mask.astype(np.uint8) * 255)
    rgba = np.dstack([crop_scan, alpha]).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(out_path)
    return (x0, y0, x1, y1)


def main():
    base = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="根据掩码图从扫描图提取印章")
    parser.add_argument("--scans", default=os.path.join(base, "scans", "scans"),
                        help="扫描图目录（默认 staver/scans/scans）")
    parser.add_argument("--masks", default=os.path.join(base, "ground-truth-maps",
                                                        "ground-truth-maps"),
                        help="掩码图目录（默认 staver/ground-truth-maps/ground-truth-maps）")
    parser.add_argument("--output", default=os.path.join(base, "extracted_stamps"),
                        help="输出目录（默认 staver/extracted_stamps）")
    parser.add_argument("--padding", type=int, default=0,
                        help="掩码外接框四周扩展像素数（默认 0）")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    mask_files = sorted(f for f in os.listdir(args.masks) if f.endswith("-gt.png"))
    done = 0
    skipped = 0

    for name in mask_files:
        sid = name[:-len("-gt.png")]
        scan_path = os.path.join(args.scans, f"{sid}.png")
        gt_path = os.path.join(args.masks, name)
        out_path = os.path.join(args.output, f"{sid}.png")

        if not os.path.exists(scan_path):
            skipped += 1
            continue

        bbox = extract_stamp(scan_path, gt_path, out_path, padding=args.padding)
        if bbox is None:
            skipped += 1
            continue
        done += 1

    print(f"完成：成功提取 {done} 枚印章，跳过 {skipped} 个（缺少扫描图或无前景）")
    print(f"输出目录：{args.output}")


if __name__ == "__main__":
    main()
