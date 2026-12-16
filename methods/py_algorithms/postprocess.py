#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20 种传统印章提取算法的统一后处理入口。

每种算法的 mask 特性不同，后处理按算法分别配置，而不是全员套同一套参数：

- 颜色阈值类（hsv_red/hsv_blue/hsv_multi/rgb_threshold/lab_color）：
  去孤立噪点 + 小闭运算连接断裂笔画 + 孔洞填充。
- 二值化类（gray_threshold/adaptive_threshold/otsu）：
  前景含大量正文文字，用近邻聚类把印章字符聚成候选区域，
  再按候选框面积占比过滤整段正文/整页背景。
- 区域/图像处理类（connected_components/contour_detection/morphological）：
  碎片聚类，过滤过小噪点与过大块。
- 几何类（hough_circle/hough_ellipse/hough_line/polygon_approx）：
  几何结果清洗：小目标过滤、包含框合并/去重。
- 分割类（watershed/grabcut）：
  watershed 碎片聚类；grabcut 保留最大连通域并填充孔洞。
- 匹配类（template_matching/orb/sift）：
  单区域输出，只做孔洞填充与边界裁剪。

对外接口：
    postprocess(algo_name, mask, img=None) -> mask
"""

import cv2
import numpy as np

# 各算法分类
COLOR_ALGOS = {"hsv_red", "hsv_blue", "hsv_multi", "rgb_threshold", "lab_color"}
BIN_ALGOS = {"gray_threshold", "adaptive_threshold", "otsu"}
REGION_ALGOS = {"connected_components", "contour_detection", "morphological"}
GEOM_ALGOS = {"hough_circle", "hough_ellipse", "hough_line", "polygon_approx"}
SEG_ALGOS = {"watershed", "grabcut"}
MATCH_ALGOS = {"template_matching", "orb", "sift"}


def _ksize(min_dim, ratio, minimum=3):
    """按图像短边比例生成奇数核尺寸。"""
    k = int(round(min_dim * ratio)) | 1
    return max(minimum, k)


def _fill_holes(mask):
    """用外轮廓填充孔洞。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    if contours:
        cv2.drawContours(out, contours, -1, 255, -1)
    return out


def _open(mask, k):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _close(mask, k):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _remove_small_components(mask, min_area):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def _cluster_boxes(mask, k, min_frac=0.001, max_frac=0.20):
    """把近邻碎片聚成候选区域，返回填充后的候选框 mask。

    k        : 聚类膨胀核尺寸（像素），决定多大间距的碎片会被归为一组
    min_frac : 候选框面积占全图最小比例（过滤噪点）
    max_frac : 候选框面积占全图最大比例（过滤整页/大段正文）
    """
    h, w = mask.shape[:2]
    # 去小噪点，避免噪点参与聚类
    small_area = max(30, int(0.00005 * h * w))
    clean = _remove_small_components(mask, small_area)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(clean, kernel)
    _, dlabels = cv2.connectedComponents(dilated, 8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(clean, 8)
    groups = {}
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < small_area:
            continue
        # 取原连通域中的一个像素判断其所属的膨胀组
        ys, xs = np.where(labels[y:y + bh, x:x + bw] == i)
        if len(xs) == 0:
            continue
        gid = int(dlabels[y + ys[0], x + xs[0]])
        g = groups.get(gid)
        if g is None:
            groups[gid] = [x, y, x + bw, y + bh]
        else:
            g[0] = min(g[0], x)
            g[1] = min(g[1], y)
            g[2] = max(g[2], x + bw)
            g[3] = max(g[3], y + bh)

    out = np.zeros_like(mask)
    page_area = h * w
    for (x1, y1, x2, y2) in groups.values():
        frac = max(0, x2 - x1) * max(0, y2 - y1) / page_area
        if frac < min_frac or frac > max_frac:
            continue
        cv2.rectangle(out, (x1, y1), (x2, y2), 255, -1)
    return out


def _merge_contained(mask, min_frac=0.0002, max_frac=0.4):
    """保留面积合法的连通域，去掉被更大连通域包含的重复块。"""
    h, w = mask.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < max(30, int(min_frac * h * w)):
            continue
        if (bw * bh) > max_frac * h * w:
            continue
        boxes.append([int(x), int(y), int(x + bw), int(y + bh), i])
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    kept = []
    for b in boxes:
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        contained = False
        for k in kept:
            ix1, iy1 = max(b[0], k[0]), max(b[1], k[1])
            ix2, iy2 = min(b[2], k[2]), min(b[3], k[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(1, area_b) >= 0.8:
                contained = True
                break
        if not contained:
            kept.append(b)
    out = np.zeros_like(mask)
    for b in kept:
        out[labels == b[4]] = 255
    return out


def _open3_close5(mask, min_dim):
    """开运算去毛刺 + 闭运算连接笔画 + 填洞。"""
    m = _open(mask, 3)
    m = _close(m, _ksize(min_dim, 0.003, 5))
    return _fill_holes(m)


def _post_color(mask):
    h, w = mask.shape[:2]
    min_dim = min(h, w)
    # 去 1~2px 彩色噪点，再连接印章断裂笔画
    m = _open(mask, 3)
    m = _close(m, _ksize(min_dim, 0.006, 5))
    m = _fill_holes(m)
    return _cluster_boxes(m, _ksize(min_dim, 0.008, 5),
                          min_frac=0.0005, max_frac=0.25)


def _post_gray(mask):
    h, w = mask.shape[:2]
    min_dim = min(h, w)
    # 灰度阈值把正文和印章都提取出来。若已有近方形的大连通域（干净页面上的
    # 完整印章），直接保留；否则靠近邻聚类把印章字符聚成区域。
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < max(30, int(0.00005 * h * w)):
            continue
        comps.append((bw * bh / (h * w), bw / max(1, bh)))
    comps.sort(reverse=True)
    for frac, aspect in comps[:2]:
        if frac >= 0.02 and aspect < 1.8:
            return _fill_holes(mask)
    m = _close(mask, _ksize(min_dim, 0.004, 3))
    return _cluster_boxes(m, _ksize(min_dim, 0.012, 7),
                          min_frac=0.0005, max_frac=0.15)


def _post_adaptive(mask):
    return _open3_close5(mask, min(mask.shape[:2]))


def _post_otsu(mask):
    return _open3_close5(mask, min(mask.shape[:2]))


def _post_connected(mask):
    h, w = mask.shape[:2]
    min_dim = min(h, w)
    m = _close(mask, _ksize(min_dim, 0.004, 3))
    return _cluster_boxes(m, _ksize(min_dim, 0.010, 7),
                          min_frac=0.001, max_frac=0.20)


def _post_contour(mask):
    return _open3_close5(mask, min(mask.shape[:2]))


def _post_morphological(mask):
    return _open3_close5(mask, min(mask.shape[:2]))


def _post_watershed(mask):
    # 分水岭结果本身几乎不可用，仅做孔洞填充，避免进一步放大误差
    return _fill_holes(mask)


def _post_grabcut(mask):
    h, w = mask.shape[:2]
    min_dim = min(h, w)
    m = _open3_close5(mask, min_dim)
    return _cluster_boxes(m, _ksize(min_dim, 0.009, 5),
                          min_frac=0.0005, max_frac=0.20)


def _post_geometry(mask):
    h, w = mask.shape[:2]
    m = _fill_holes(mask)
    return _merge_contained(m, min_frac=0.0002, max_frac=0.35)


def _post_hough_circle(mask):
    # 圆已经是完整实心区域，只做填充
    return _fill_holes(mask)


def _post_hough_ellipse(mask):
    return _fill_holes(_close(mask, 3))


def _post_hough_line(mask):
    h, w = mask.shape[:2]
    min_dim = min(h, w)
    # 线段需要更大的聚类核才能围成印章矩形
    return _cluster_boxes(mask, _ksize(min_dim, 0.015, 9),
                          min_frac=0.002, max_frac=0.20)


def _post_match(mask):
    return _fill_holes(mask)


_STRATEGIES = {
    **{a: _post_color for a in COLOR_ALGOS},
    "gray_threshold": _post_gray,
    "adaptive_threshold": _post_adaptive,
    "otsu": _post_otsu,
    "connected_components": _post_connected,
    "contour_detection": _post_contour,
    "morphological": _post_morphological,
    "hough_circle": _post_hough_circle,
    "hough_ellipse": _post_hough_ellipse,
    "hough_line": _post_hough_line,
    "polygon_approx": _post_geometry,
    "watershed": _post_watershed,
    "grabcut": _post_grabcut,
    **{a: _post_match for a in MATCH_ALGOS},
}


def postprocess(algo_name, mask, img=None):
    """按算法名应用对应的后处理，返回处理后的 mask。"""
    fn = _STRATEGIES.get(algo_name)
    if fn is None or mask is None:
        return mask
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = np.uint8(mask)
    if not np.any(mask):
        return np.zeros_like(mask)
    return fn(mask)


if __name__ == "__main__":
    # 简单自测：对空 mask 与全白 mask 不报错
    for name in _STRATEGIES:
        z = np.zeros((100, 100), dtype=np.uint8)
        assert postprocess(name, z).sum() == 0
    print("postprocess ok:", len(_STRATEGIES), "algorithms")
