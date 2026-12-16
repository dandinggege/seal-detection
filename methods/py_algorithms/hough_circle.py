#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 11：Hough Circle 圆形检测。

原理：利用霍夫变换在参数空间中累积圆形投票，检测规则圆形公章；
不适合方形、椭圆形印章。
"""

import cv2
import numpy as np

import common


def detect(img, min_radius=15):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(gray.shape) // 4,
        param1=100, param2=30, minRadius=min_radius, maxRadius=0,
    )
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        for (x, y, r) in circles:
            cv2.circle(mask, (x, y), r, 255, -1)
    return mask


def main():
    img, args = common.init_args("Hough Circle 圆形检测")
    mask = detect(img)
    mask = common.apply_postprocess("hough_circle", mask, img)
    common.save_results(img, mask, args, "hough_circle")


if __name__ == "__main__":
    main()
