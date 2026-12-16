#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 6：灰度阈值检测。

原理：印章（尤其是黑色印章）通常比纸张颜色更深，将灰度图低于固定阈值的
像素视为印章区域。
"""

import cv2

import common


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
    return mask


def main():
    img, args = common.init_args("灰度阈值检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("gray_threshold", mask, img)
    common.save_results(img, mask, args, "gray_threshold")


if __name__ == "__main__":
    main()
