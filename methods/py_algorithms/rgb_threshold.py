#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 4：RGB 颜色阈值检测。

原理：利用 RGB 通道差异，检测红色通道明显高于绿色、蓝色通道的像素，
适合提取红色印章；对光照变化较敏感。
"""

import numpy as np

import common


def detect(img):
    b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    # 红色：R 明显大于 G 和 B
    mask = ((r - g) > 40) & ((r - b) > 40) & (r > 80)
    return (mask * 255).astype(np.uint8)


def main():
    img, args = common.init_args("RGB 颜色阈值检测")
    mask = detect(img)
    mask = common.keep_largest_components(mask, args.min_area)
    mask = common.apply_postprocess("rgb_threshold", mask, img)
    common.save_results(img, mask, args, "rgb_threshold")


if __name__ == "__main__":
    main()
