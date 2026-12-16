#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""印章提取算法的公共工具。

约定：每个算法文件实现 `detect(img) -> mask`，其中：
- img   : BGR 顺序的 ndarray
- mask  : 单通道 uint8 二值掩码，255 表示印章区域

用法（在各算法文件同目录下）：
    python xxx.py <图像路径> [--out-dir results] [--min-area N] [--show]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from postprocess import postprocess as _apply_postprocess


def apply_postprocess(algo_name, mask, img=None):
    """调用 postprocess 模块中该算法对应的后处理。"""
    return _apply_postprocess(algo_name, mask, img)


def init_args(description, extra=None):
    """解析命令行参数并加载输入图像，返回 (image_bgr, args)。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("image", help="输入图像路径")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results",
                        help="输出目录")
    parser.add_argument("--min-area", type=int, default=0,
                        help="过滤掉面积小于该值的连通域（0 表示不过滤）")
    parser.add_argument("--show", action="store_true", help="弹出窗口显示结果")
    if extra:
        for name, kwargs in extra.items():
            parser.add_argument(name, **kwargs)
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"无法读取图像：{args.image}")
    return img, args


def save_results(img, mask, args, algo):
    """保存掩码与叠加结果图。"""
    out_dir = args.out_dir / algo
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    mask_path = out_dir / f"{stem}_mask.png"
    overlay_path = out_dir / f"{stem}_overlay.png"
    cv2.imwrite(str(mask_path), mask)

    # 绿色半透明高亮印章区域（印章多为红色，用绿色便于区分）
    overlay = img.copy()
    color = np.zeros_like(img)
    color[:] = (0, 255, 0)
    blended = cv2.addWeighted(img, 0.35, color, 0.65, 0)
    overlay[mask > 0] = blended[mask > 0]
    cv2.imwrite(str(overlay_path), overlay)

    if args.show:
        cv2.imshow(algo, overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"[{algo}] 掩码像素数={int(np.count_nonzero(mask))} -> {mask_path}")
    return mask_path, overlay_path


def mask_from_boxes(shape, boxes):
    """把边界框列表 [(x, y, w, h), ...] 渲染成掩码。"""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for (x, y, w, h) in boxes:
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    return mask


def mask_from_contours(shape, contours):
    """把轮廓列表渲染成填充掩码。"""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, contours, -1, 255, -1)
    return mask


def keep_largest_components(mask, min_area=0, max_components=0):
    """按连通域面积筛选，可只保留面积最大的 N 个连通域。"""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    comps = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            comps.append((area, i))
    comps.sort(reverse=True)
    if max_components > 0:
        comps = comps[:max_components]
    for _, i in comps:
        out[labels == i] = 255
    return out
