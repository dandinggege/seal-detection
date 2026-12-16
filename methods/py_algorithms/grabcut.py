#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 17：GrabCut 图割分割。

原理：以图像中心较大矩形作为初始区域，用 GrabCut 迭代分离前景（印章）
与背景。注意：原本是交互式分割，需要初始框/Mask，批量自动场景效果有限。
"""

import cv2
import numpy as np

import common


def detect(img):
    h, w = img.shape[:2]
    rect = (max(w // 10, 1), max(h // 10, 1), max(w * 8 // 10, 1), max(h * 8 // 10, 1))

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)

    out = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return out


def main():
    img, args = common.init_args("GrabCut 图割分割")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("grabcut", mask, img)
    common.save_results(img, mask, args, "grabcut")


if __name__ == "__main__":
    main()
