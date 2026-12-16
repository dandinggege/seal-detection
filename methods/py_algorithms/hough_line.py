#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 13：Hough Line 直线检测。

原理：检测图像中的直线段，用于定位方形、长方形印章的边界；
文字笔画线条可能造成干扰。
"""

import cv2
import numpy as np

import common


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=30, maxLineGap=10)

    mask = np.zeros(gray.shape, dtype=np.uint8)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(mask, (x1, y1), (x2, y2), 255, 3)
    return mask


def main():
    img, args = common.init_args("Hough Line 直线检测")
    mask = detect(img)
    mask = common.apply_postprocess("hough_line", mask, img)
    common.save_results(img, mask, args, "hough_line")


if __name__ == "__main__":
    main()
