#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 3：HSV 多颜色检测。

原理：设置红、蓝、紫等多组色相阈值，分别提取后合并，覆盖多种颜色的印章。
"""

import cv2

import common

# 各颜色对应的 HSV 色相范围（H, S, V 下限 / 上限）
COLOR_RANGES = [
    ((0, 40, 40), (10, 255, 255)),     # 红（低段）
    ((170, 40, 40), (180, 255, 255)),  # 红（高段）
    ((100, 40, 40), (130, 255, 255)),  # 蓝
    ((130, 40, 40), (160, 255, 255)),  # 紫
]


def detect(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = None
    for lower, upper in COLOR_RANGES:
        m = cv2.inRange(hsv, lower, upper)
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    return mask


def main():
    img, args = common.init_args("HSV 多颜色检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("hsv_multi", mask, img)
    common.save_results(img, mask, args, "hsv_multi")


if __name__ == "__main__":
    main()
