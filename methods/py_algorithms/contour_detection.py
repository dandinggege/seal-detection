#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 10：Contour 轮廓检测。

原理：在前景二值图上提取轮廓，按面积等几何特征筛选出候选印章区域。
"""

import cv2

import common


def detect(img, min_area_ratio=0.001):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = fg.shape
    min_area = min_area_ratio * h * w
    keep = [c for c in contours if cv2.contourArea(c) >= min_area]
    return common.mask_from_contours(img.shape, keep)


def main():
    img, args = common.init_args("Contour 轮廓检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("contour_detection", mask, img)
    common.save_results(img, mask, args, "contour_detection")


if __name__ == "__main__":
    main()
