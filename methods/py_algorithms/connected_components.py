#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 9：Connected Components 连通域检测。

原理：先做前景二值化，再根据像素连通性把候选区域划分为独立连通域，
快速获取候选框；印章文字断裂时可能分散为多个连通域。
"""

import cv2

import common


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    mask = common.keep_largest_components(fg, min_area=0)
    # 保留除背景外的连通域，去掉极小噪点
    mask = common.keep_largest_components(mask, min_area=50)
    return mask


def main():
    img, args = common.init_args("Connected Components 连通域检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("connected_components", mask, img)
    common.save_results(img, mask, args, "connected_components")


if __name__ == "__main__":
    main()
