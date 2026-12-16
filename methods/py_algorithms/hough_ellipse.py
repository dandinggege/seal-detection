#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 12：Hough Ellipse 椭圆检测。

原理：先提取轮廓，再对每个轮廓做最小外接椭圆拟合（fitEllipse），
按形状比例筛选椭圆印章；对不完整边缘较敏感。
"""

import cv2

import common


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = fg * 0
    for c in contours:
        if len(c) < 5:
            continue
        (x, y), (w, h), angle = cv2.fitEllipse(c)
        # 椭圆的长短轴比应接近圆形，且尺寸足够大
        if min(w, h) >= 15 and max(w, h) / max(min(w, h), 1e-6) <= 1.6:
            cv2.ellipse(mask, (int(x), int(y)), (int(w // 2), int(h // 2)),
                        angle, 0, 360, 255, -1)
    return mask


def main():
    img, args = common.init_args("Hough Ellipse 椭圆检测")
    mask = detect(img)
    mask = common.apply_postprocess("hough_ellipse", mask, img)
    common.save_results(img, mask, args, "hough_ellipse")


if __name__ == "__main__":
    main()
