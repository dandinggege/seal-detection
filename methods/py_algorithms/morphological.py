#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 15：形态学处理。

原理：对前景掩码做膨胀、腐蚀、闭运算，连接印章中断裂的文字笔画，
改善候选区域的连续性。注意：它是预处理手段，不是独立检测器。
"""

import cv2
import numpy as np

import common


def detect(img, ksize=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    return closed


def main():
    img, args = common.init_args("形态学处理")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("morphological", mask, img)
    common.save_results(img, mask, args, "morphological")


if __name__ == "__main__":
    main()
