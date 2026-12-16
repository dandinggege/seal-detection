#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 19：ORB 特征匹配。

原理：提取模板与图像的 ORB 局部特征并匹配，通过单应矩阵定位模板位置；
对旋转和一定尺度变化有适应性，但需要模板、不是通用检测器。
"""

import cv2
import numpy as np

import common


def detect(img, template, min_matches=10):
    det = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = det.detectAndCompute(template, None)
    kp2, des2 = det.detectAndCompute(img, None)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)

    if des1 is None or des2 is None:
        print("[orb] 特征不足，无法匹配")
        return mask

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
    if len(matches) < min_matches:
        print(f"[orb] 匹配点过少：{len(matches)}")
        return mask

    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        print("[orb] 无法估计单应矩阵")
        return mask

    th, tw = template.shape[:2]
    pts = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
    dst_pts = cv2.perspectiveTransform(pts, H)
    cv2.fillPoly(mask, [np.int32(dst_pts)], 255)
    print(f"[orb] 匹配点数={len(matches)}")
    return mask


def main():
    extra = {"--template": dict(type=str, required=True, help="模板印章图像路径")}
    img, args = common.init_args("ORB 特征匹配", extra=extra)
    template = cv2.imread(args.template)
    if template is None:
        raise SystemExit(f"无法读取模板：{args.template}")
    mask = detect(img, template)
    mask = common.apply_postprocess("orb", mask, img)
    common.save_results(img, mask, args, "orb")


if __name__ == "__main__":
    main()
