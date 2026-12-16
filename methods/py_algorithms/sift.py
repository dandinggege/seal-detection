#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算法 20：SIFT 特征匹配。

原理：提取模板与图像的 SIFT 尺度不变特征并匹配，通过单应矩阵定位模板；
特征匹配能力较强，但计算量较大且需要模板。
"""

import cv2
import numpy as np

import common


def detect(img, template, min_matches=10):
    det = cv2.SIFT_create()
    kp1, des1 = det.detectAndCompute(template, None)
    kp2, des2 = det.detectAndCompute(img, None)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)

    if des1 is None or des2 is None:
        print("[sift] 特征不足，无法匹配")
        return mask

    bf = cv2.BFMatcher()
    matches = sorted(bf.knnMatch(des1, des2, k=2), key=lambda m: m[0].distance)
    good = [m for m in matches if m[0].distance < 0.75 * m[1].distance]
    if len(good) < min_matches:
        print(f"[sift] 良好匹配点过少：{len(good)}")
        return mask

    src = np.float32([kp1[m[0].queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m[0].trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        print("[sift] 无法估计单应矩阵")
        return mask

    th, tw = template.shape[:2]
    pts = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
    dst_pts = cv2.perspectiveTransform(pts, H)
    cv2.fillPoly(mask, [np.int32(dst_pts)], 255)
    print(f"[sift] 良好匹配点数={len(good)}")
    return mask


def main():
    extra = {"--template": dict(type=str, required=True, help="模板印章图像路径")}
    img, args = common.init_args("SIFT 特征匹配", extra=extra)
    template = cv2.imread(args.template)
    if template is None:
        raise SystemExit(f"无法读取模板：{args.template}")
    mask = detect(img, template)
    mask = common.apply_postprocess("sift", mask, img)
    common.save_results(img, mask, args, "sift")


if __name__ == "__main__":
    main()
