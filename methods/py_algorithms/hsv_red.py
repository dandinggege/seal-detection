#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 1：HSV 红色阈值检测。

原理：红色在 HSV 色相环上跨越 0 度（约 0-10 与 170-180 两段），
分别对两段设定阈值并合并，提取红色像素区域。
"""

import cv2

import common


def detect(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (0, 40, 40), (10, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 40, 40), (180, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)
    return mask


def main():
    img, args = common.init_args("HSV 红色阈值检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("hsv_red", mask, img)
    common.save_results(img, mask, args, "hsv_red")


if __name__ == "__main__":
    main()
