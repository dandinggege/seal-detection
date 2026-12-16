#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 18：Template Matching 模板匹配。

原理：用已知印章模板在图像上滑动计算相似度，定位最佳匹配区域；
只对固定模板有效，不适合未知印章。
"""

import cv2
import numpy as np

import common


def detect(img, template):
    th, tw = template.shape[:2]
    ih, iw = img.shape[:2]
    # 模板大于图像时等比缩小
    if th > ih or tw > iw:
        scale = min(ih / th, iw / tw)
        template = cv2.resize(template, (int(tw * scale), int(th * scale)))
        th, tw = template.shape[:2]

    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    x, y = max_loc

    mask = np.zeros((ih, iw), dtype=np.uint8)
    cv2.rectangle(mask, (x, y), (x + tw, y + th), 255, -1)
    print(f"[template_matching] 匹配得分={max_val:.3f}，位置=({x},{y})")
    return mask


def main():
    extra = {"--template": dict(type=str, required=True, help="模板印章图像路径")}
    img, args = common.init_args("Template Matching 模板匹配", extra=extra)
    template = cv2.imread(args.template)
    if template is None:
        raise SystemExit(f"无法读取模板：{args.template}")
    mask = detect(img, template)
    mask = common.apply_postprocess("template_matching", mask, img)
    common.save_results(img, mask, args, "template_matching")


if __name__ == "__main__":
    main()
