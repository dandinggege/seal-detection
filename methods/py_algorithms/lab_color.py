#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 5：Lab 颜色空间检测。

原理：Lab 空间中 a 通道表示红绿分量、b 通道表示黄蓝分量，
利用通道差异提取红色、蓝色印章，对亮度变化相对稳健。
"""

import cv2
import numpy as np

import common


def detect(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = lab[:, :, 0], lab[:, :, 1].astype(np.int16), lab[:, :, 2].astype(np.int16)
    # a 高 -> 偏红；b 低 -> 偏蓝
    red = a > 130
    blue = b < 120
    mask = (red | blue).astype(np.uint8) * 255
    return mask


def main():
    img, args = common.init_args("Lab 颜色空间检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("lab_color", mask, img)
    common.save_results(img, mask, args, "lab_color")


if __name__ == "__main__":
    main()
