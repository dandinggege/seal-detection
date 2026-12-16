#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 2：HSV 蓝色阈值检测。

原理：蓝色在 HSV 色相环约 100-130 度区间，设定阈值提取蓝色像素区域。
"""

import cv2

import common


def detect(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (100, 40, 40), (130, 255, 255))
    return mask


def main():
    img, args = common.init_args("HSV 蓝色阈值检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("hsv_blue", mask, img)
    common.save_results(img, mask, args, "hsv_blue")


if __name__ == "__main__":
    main()
