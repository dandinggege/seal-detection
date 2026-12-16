#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 16：Watershed 分水岭分割。

原理：基于距离变换生成前景标记，用分水岭算法分割并定位印章区域。
通常需要初始标记，适合辅助定位复杂区域。
"""

import cv2
import numpy as np

import common


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 噪声去除
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=2)

    # 确定背景与前景区域
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(img, markers)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[markers > 1] = 255
    return mask


def main():
    img, args = common.init_args("Watershed 分水岭分割")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("watershed", mask, img)
    common.save_results(img, mask, args, "watershed")


if __name__ == "__main__":
    main()
