#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 14：Polygon Approximation 多边形近似。

原理：对轮廓做多边形近似（Douglas-Peucker），识别近似四边形的方形、
矩形印章；结果依赖轮廓质量。
"""

import cv2

import common


def detect(img, min_area_ratio=0.001):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = fg.shape
    min_area = min_area_ratio * h * w
    mask = fg * 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if 4 <= len(approx) <= 6:
            cv2.drawContours(mask, [approx], -1, 255, -1)
    return mask


def main():
    img, args = common.init_args("Polygon Approximation 多边形近似")
    mask = detect(img)
    mask = common.apply_postprocess("polygon_approx", mask, img)
    common.save_results(img, mask, args, "polygon_approx")


if __name__ == "__main__":
    main()
