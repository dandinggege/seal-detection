#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 8：Otsu 阈值分割。

原理：自动计算使类间方差最大的全局二值化阈值，无需手动设置，适合深色印章。
"""

import cv2

import common


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def main():
    img, args = common.init_args("Otsu 阈值分割")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("otsu", mask, img)
    common.save_results(img, mask, args, "otsu")


if __name__ == "__main__":
    main()
