#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量运行所有印章提取算法（无需模板的算法）。

用法：
    python run_all.py <图像路径> [--out-dir results]

模板匹配类（template_matching/orb/sift）需要 --template，请单独运行。
"""

import importlib
import sys
from pathlib import Path

import common

# (模块名, 显示名)
ALGOS = [
    ("hsv_red", "HSV 红色阈值"),
    ("hsv_blue", "HSV 蓝色阈值"),
    ("hsv_multi", "HSV 多颜色"),
    ("rgb_threshold", "RGB 颜色阈值"),
    ("lab_color", "Lab 颜色空间"),
    ("gray_threshold", "灰度阈值"),
    ("adaptive_threshold", "自适应阈值"),
    ("otsu", "Otsu 阈值"),
    ("connected_components", "连通域检测"),
    ("contour_detection", "轮廓检测"),
    ("morphological", "形态学处理"),
    ("hough_circle", "霍夫圆检测"),
    ("hough_ellipse", "椭圆检测"),
    ("hough_line", "直线检测"),
    ("polygon_approx", "多边形近似"),
    ("watershed", "分水岭分割"),
    ("grabcut", "GrabCut 分割"),
]


def main():
    img, args = common.init_args("批量运行所有印章提取算法")
    for module_name, display in ALGOS:
        try:
            mod = importlib.import_module(module_name)
            mask = mod.detect(img)
            mask = common.keep_largest_components(mask, args.min_area)
            mask = common.apply_postprocess(module_name, mask, img)
            common.save_results(img, mask, args, module_name)
        except Exception as exc:  # noqa: BLE001
            print(f"[{module_name}] 运行失败：{exc}")


if __name__ == "__main__":
    main()
