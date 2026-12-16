#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 7：自适应阈值检测。

原理：根据局部邻域亮度动态计算每个像素的阈值，适合光照不均匀的扫描件，
对黑色、褪色印章有一定效果。
"""

import cv2

import common


def detect(img, block_size=31, c=15):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c,
    )
    return mask


def main():
    img, args = common.init_args("自适应阈值检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("adaptive_threshold", mask, img)
    common.save_results(img, mask, args, "adaptive_threshold")


if __name__ == "__main__":
    main()
