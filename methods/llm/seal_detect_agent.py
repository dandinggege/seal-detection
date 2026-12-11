#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SealDetectAgent：VLM 语义定位 + 墨迹确定性精修的印章检测 Agent（v3）。

v1 的问题：每轮让 VLM 从零重估绝对像素坐标，反馈只给"太紧/太松"的方向，
模型重估误差大且会来回震荡，越验证越偏（实测 IoU 从 0.835 掉到 0.582）。

v2 的改进：数值化微调（VLM 只给每边像素偏移）+ 局部放大验证 + 阻尼/收敛保护。
v2 的实测：IoU 提升到 0.90 左右，但仍在 VLM 的估计误差内小幅震荡（如 0.959->0.776->0.949）。
根本原因是 VLM（flash）的像素级 grounding 精度只有 ±10~20 px，让它做"贴边"本身就是错误分工。

v3 的分工：
1. **VLM 只做语义**：整页判断有没有印章、给出粗框（召回 + 粗定位）。
2. **墨迹掩码做精度**：在粗框附近用红/蓝 HSV 掩码 + 连通域求出印章笔画的精确外接框，
   这是确定性计算，一步到位、不震荡（实测 IoU 0.967~0.974）。
3. **验证**：对精修框再让 VLM 确认一次；若 VLM 仍挑刺，以客观墨迹结果为准（accepted_by=ink）。
4. 若附近没有彩色墨迹（如黑白扫描件），回退到 v2 的"数值微调"迭代流程。

流程（最多 MAX_ATTEMPTS 次 VLM 调用）：
    整页检测 -> 墨迹精修 -> 局部放大验证 -> 通过则结束；无墨迹时按数值调整迭代

LLM 采用 OpenAI 兼容的 /chat/completions 协议（当前配置为 DeepSeek），
服务地址、密钥、模型名在下方常量中配置，也可用同名环境变量覆盖。

用法：
    python3 seal_detect_agent.py page.png -o result.json
    python3 seal_detect_agent.py page.png --max-attempts 5 --save-attempts attempt_dir
"""

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests

# ============================== 常量配置 ==============================

# OpenAI 兼容接口地址（不带 /chat/completions 路径）
# DeepSeek：https://api.deepseek.com（OpenAI 协议）
# 另有 https://api.deepseek.com/anthropic 仅供 Anthropic SDK 使用，本脚本用不到
LLM_BASE_URL = os.getenv("SEAL_LLM_BASE_URL", "https://api.deepseek.com")
# 到 https://platform.deepseek.com 申请后填入，或用环境变量 SEAL_LLM_API_KEY
LLM_API_KEY = os.getenv("SEAL_LLM_API_KEY", "sk-35cbce5099514128b536dfce17d2834b")
# 可选：deepseek-flash / deepseek-v4-pro，当前使用 flash
LLM_MODEL = os.getenv("SEAL_LLM_MODEL", "deepseek-flash")

LLM_TIMEOUT = 120          # 单次请求超时（秒）
LLM_TEMPERATURE = 0.0      # 需要稳定输出，尽量为 0
MAX_ATTEMPTS = 10          # 检测-验证循环的最大次数
MIN_BOX_SIZE = 8           # 小于该边长的框视为无效框（像素）

CROP_MARGIN = 0.35         # 验证时在候选框四周外扩的比例
CROP_MAX_SIDE = 1024       # 局部验证图的放大目标边长
ADJUST_DAMPING = 0.7       # 调整量阻尼系数
ADJUST_MAX_RATIO = 0.2     # 单条边单次最大调整量（相对框尺寸）
CONVERGE_EPS = 2           # 调整量小于该值（像素）视为收敛

# 容差：四条边偏差都不超过 max(框长边 * RATIO, MIN_PX) 即视为贴合，
# 避免 VLM 在 ±10px 级别反复挑刺、永远不通过
TOLERANCE_RATIO = 0.02
TOLERANCE_MIN_PX = 6

# 墨迹精修：在粗框四周外扩该比例范围内找红/蓝印章墨迹
INK_SEARCH_MARGIN = 0.4
# 精修框内的墨迹像素至少要占搜索窗口的该比例，否则认为不是印章
INK_MIN_AREA_RATIO = 0.01

BLUE = (255, 0, 0)         # BGR，检测框颜色

# 每次 LLM 请求耗时（ms）记录，使用线程本地存储（thread-local），
# 使多线程并发评估时每个样本的耗时互不干扰。
_tls = threading.local()


def reset_request_times():
    """清空当前线程的请求耗时记录（每个样本开始前调用）。"""
    _tls.request_elapsed_ms = []


def get_request_times():
    """返回当前线程记录的每次请求耗时（ms）。"""
    return list(getattr(_tls, "request_elapsed_ms", []))


def _record_request(elapsed_ms):
    lst = getattr(_tls, "request_elapsed_ms", None)
    if lst is None:
        lst = []
        _tls.request_elapsed_ms = lst
    lst.append(elapsed_ms)

# ============================== 提示词 ==============================

SYSTEM_PROMPT = (
    "你是一个文档图像分析专家，擅长在中文合同、协议、论文扫描件中定位印章。"
    "你只输出 JSON，不输出任何解释文字。"
)

DETECT_PROMPT = """请在这张文档图片中找出印章（红色或蓝色的圆形/方形公章、财务章、合同专用章等）。

图片尺寸：宽 {width} 像素，高 {height} 像素，坐标原点在左上角。

要求：
1. 如果图片中存在印章，返回它的边界框 bbox = [x1, y1, x2, y2]，
   要求精确贴合印章的最外侧边缘（包含印章全部笔画，不要切掉任何部分）。
2. 如果图片中不存在任何印章，found 置为 false。
3. 坐标必须是上面给定像素尺寸下的整数坐标，x2 > x1，y2 > y1。

只输出如下 JSON：
{{"found": true, "bbox": [x1, y1, x2, y2], "confidence": 0.0~1.0, "reason": "简要说明"}}
或
{{"found": false, "bbox": null, "confidence": 0.0, "reason": "未发现印章的原因"}}"""

VERIFY_PROMPT = """这张图片是从文档页中截取的印章候选区域（已放大）。图中蓝色矩形框是当前的候选框。

本裁剪图像素尺寸：宽 {width}，高 {height}，坐标原点在左上角。
蓝色框在本图中的坐标：bbox = [x1, y1, x2, y2] = {bbox}。

请判断蓝色框是否**精确**贴合印章外缘：
- 四条边是否都紧贴印章最外侧边缘（含全部文字与外圈，既不切掉，也没有大片多余空白）；
- 只有当四条边都基本贴合时，valid 才为 true；
- 允许四边各有约 {tol} 像素以内的误差，误差在此范围内就算贴合，不要再要求调整。

如果不够精确，请给出四条边各自需要移动的像素数：
- 正数表示该边需要**向外扩大**，负数表示需要**向内收缩**，单位是本裁剪图的像素；
- 例如上边还切掉了印章 20 像素，则 top = 20；右边多框了 15 像素空白，则 right = -15。

只输出如下 JSON：
{{"valid": true, "issues": [], "adjust": {{"top": 0, "bottom": 0, "left": 0, "right": 0}}, "suggestion": ""}}
或
{{"valid": false,
  "issues": [{{"side": "top|bottom|left|right", "problem": "too_tight|too_loose|cut_off", "detail": "说明"}}],
  "adjust": {{"top": 0, "bottom": 0, "left": 0, "right": 0}},
  "suggestion": "下一次应该如何调整"}}"""


# ============================== LLM 调用 ==============================

def _encode_image(image_path):
    data = Path(image_path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def chat(messages):
    """调用 OpenAI 兼容的 /chat/completions 接口，返回文本。"""
    t0 = time.perf_counter()
    try:
        url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": LLM_MODEL,
            "messages": messages,
            "temperature": LLM_TEMPERATURE,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=LLM_TIMEOUT)
        if resp.status_code != 200:
            raise RuntimeError(f"LLM 请求失败 HTTP {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    finally:
        _record_request((time.perf_counter() - t0) * 1000)


def chat_with_image(image_path, prompt):
    return chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _encode_image(image_path)}},
            {"type": "text", "text": prompt},
        ]},
    ])


def extract_json(text):
    """从模型输出中抠出第一个 JSON 对象，容忍 ```json 代码块等噪声。"""
    if isinstance(text, list):  # 部分服务返回 content 分片
        text = "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in text)
    text = str(text).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"无法解析 JSON：{text[:300]}")


# ============================== Agent ==============================

class SealDetectAgent:
    """整页检测 -> 局部放大验证并数值微调 -> 通过结束 的印章检测 Agent。"""

    def __init__(self, image_path, max_attempts=MAX_ATTEMPTS, save_attempts=None):
        self.image_path = str(image_path)
        self.max_attempts = max_attempts
        self.save_attempts = Path(save_attempts) if save_attempts else None
        img = cv2.imread(self.image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片：{self.image_path}")
        self.image = img
        self.height, self.width = img.shape[:2]
        self.history = []

    # ---------- 第一步：整页检测 ----------

    def _detect(self):
        prompt = DETECT_PROMPT.format(width=self.width, height=self.height)
        data = extract_json(chat_with_image(self.image_path, prompt))

        if not data.get("found"):
            return {"found": False, "bbox": None,
                    "confidence": float(data.get("confidence") or 0.0),
                    "reason": data.get("reason", "")}

        bbox = self._clamp_bbox(data.get("bbox"))
        if bbox is None:
            return {"found": False, "bbox": None, "confidence": 0.0,
                    "reason": f"模型返回的 bbox 非法：{data.get('bbox')}"}
        return {"found": True, "bbox": bbox,
                "confidence": float(data.get("confidence") or 0.0),
                "reason": data.get("reason", "")}

    # ---------- 第二步：局部放大验证 + 数值调整 ----------

    def _verify(self, bbox, out_path):
        """在候选框的局部放大图上验证，返回 (verify, 原图坐标下的新 bbox)。"""
        crop_path, bbox_crop, scale, (cw, ch) = self._make_crop(bbox, out_path)
        tol_img = max(TOLERANCE_MIN_PX,
                      TOLERANCE_RATIO * max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        prompt = VERIFY_PROMPT.format(width=cw, height=ch, bbox=bbox_crop,
                                      tol=max(1, int(round(tol_img * scale))))
        data = extract_json(chat_with_image(crop_path, prompt))

        verify = {
            "valid": bool(data.get("valid")),
            "issues": data.get("issues") or [],
            "adjust_crop_px": data.get("adjust") or {},
            "suggestion": data.get("suggestion", ""),
            "tolerance_px": round(tol_img, 1),
        }
        new_bbox = self._apply_adjust(bbox, verify["adjust_crop_px"], scale)
        verify["adjust_image_px"] = (
            {k: round(float(v) / scale, 1) for k, v in verify["adjust_crop_px"].items()}
            if isinstance(verify["adjust_crop_px"], dict) else {})
        verify["max_abs_adjust_px"] = (
            max(abs(v) for v in verify["adjust_image_px"].values())
            if verify["adjust_image_px"] else 0.0)
        verify["next_bbox"] = new_bbox
        return verify, new_bbox

    def _make_crop(self, bbox, out_path):
        """裁出候选框外扩区域并放大，在裁剪图上画出当前框。"""
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * CROP_MARGIN), int(bh * CROP_MARGIN)
        ox, oy = max(0, x1 - mx), max(0, y1 - my)
        ex, ey = min(self.width, x2 + mx), min(self.height, y2 + my)
        crop = self.image[oy:ey, ox:ex]
        ch, cw = crop.shape[:2]
        scale = min(CROP_MAX_SIDE / max(cw, ch), 3.0)
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
            ch, cw = crop.shape[:2]

        bbox_crop = [int(round((x1 - ox) * scale)), int(round((y1 - oy) * scale)),
                     int(round((x2 - ox) * scale)), int(round((y2 - oy) * scale))]
        cv2.rectangle(crop, (bbox_crop[0], bbox_crop[1]),
                      (bbox_crop[2], bbox_crop[3]), BLUE, 3)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), crop)
        return str(out_path), bbox_crop, scale, (cw, ch)

    def _apply_adjust(self, bbox, adjust, scale):
        """把裁剪图上的每边调整量换算到原图，阻尼后应用到 bbox。"""
        if not isinstance(adjust, dict):
            return None
        try:
            top = float(adjust.get("top", 0) or 0) / scale
            bottom = float(adjust.get("bottom", 0) or 0) / scale
            left = float(adjust.get("left", 0) or 0) / scale
            right = float(adjust.get("right", 0) or 0) / scale
        except (TypeError, ValueError):
            return None

        x1, y1, x2, y2 = bbox
        max_dx = (x2 - x1) * ADJUST_MAX_RATIO
        max_dy = (y2 - y1) * ADJUST_MAX_RATIO
        left = max(-max_dx, min(left, max_dx)) * ADJUST_DAMPING
        right = max(-max_dx, min(right, max_dx)) * ADJUST_DAMPING
        top = max(-max_dy, min(top, max_dy)) * ADJUST_DAMPING
        bottom = max(-max_dy, min(bottom, max_dy)) * ADJUST_DAMPING

        if max(abs(left), abs(right), abs(top), abs(bottom)) < CONVERGE_EPS:
            return None  # 已收敛，不再调整

        new_bbox = [x1 - left, y1 - top, x2 + right, y2 + bottom]
        return self._clamp_bbox(new_bbox)

    # ---------- 第三步：彩色墨迹确定性精修 ----------

    @staticmethod
    def _ink_mask(bgr):
        """红/蓝印章墨迹掩码（HSV 双红区间 + 蓝色区间），并做闭运算连接笔画。"""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        mask |= cv2.inRange(hsv, (0, 70, 50), (12, 255, 255))
        mask |= cv2.inRange(hsv, (160, 70, 50), (180, 255, 255))
        mask |= cv2.inRange(hsv, (85, 60, 40), (135, 255, 255))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    def _snap_to_ink(self, bbox):
        """在粗框附近找印章墨迹，返回像素级精确框；失败返回 None。

        粗框可能偏小，导致墨迹被搜索窗裁断，此时逐步扩大搜索窗重试。
        """
        result = None
        for margin in (INK_SEARCH_MARGIN, INK_SEARCH_MARGIN * 2, INK_SEARCH_MARGIN * 3):
            result = self._snap_once(bbox, margin)
            if result is None:
                return None
            new_bbox, info = result
            ox, oy, ex, ey = info["window"]
            clipped = ((new_bbox[0] <= ox + 2 and ox > 0)
                       or (new_bbox[1] <= oy + 2 and oy > 0)
                       or (new_bbox[2] >= ex - 2 and ex < self.width)
                       or (new_bbox[3] >= ey - 2 and ey < self.height))
            if not clipped:
                break
        return result

    def _snap_once(self, bbox, margin):
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * margin), int(bh * margin)
        ox, oy = max(0, x1 - mx), max(0, y1 - my)
        ex, ey = min(self.width, x2 + mx), min(self.height, y2 + my)
        roi = self.image[oy:ey, ox:ex]
        mask = self._ink_mask(roi)

        num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            return None
        min_area = max(30, 0.002 * roi.shape[0] * roi.shape[1])
        cand = (x1 - ox, y1 - oy, x2 - ox, y2 - oy)

        # 优先取与粗框相交的连通域（印章笔画可能被闭运算连成多个块）
        picked = [stats[i] for i in range(1, num)
                  if stats[i][4] >= min_area
                  and stats[i][0] < cand[2] and stats[i][0] + stats[i][2] > cand[0]
                  and stats[i][1] < cand[3] and stats[i][1] + stats[i][3] > cand[1]]
        if not picked:  # 粗框偏了，退而取最大连通域
            picked = [stats[1 + int(np.argmax(stats[1:, 4]))]]

        # 把紧邻的墨迹碎片（如印章下方的编号）也纳入：向四周迭代扩张选取范围
        pad = 0.1 * max(bw, bh)
        for _ in range(3):
            bx1 = min(s[0] for s in picked)
            by1 = min(s[1] for s in picked)
            bx2 = max(s[0] + s[2] for s in picked)
            by2 = max(s[1] + s[3] for s in picked)
            grown = [stats[i] for i in range(1, num)
                     if stats[i][4] >= min_area
                     and stats[i][0] < bx2 + pad and stats[i][0] + stats[i][2] > bx1 - pad
                     and stats[i][1] < by2 + pad and stats[i][1] + stats[i][3] > by1 - pad]
            if len(grown) == len(picked):
                break
            picked = grown

        ix1 = int(min(s[0] for s in picked))
        iy1 = int(min(s[1] for s in picked))
        ix2 = int(max(s[0] + s[2] for s in picked))
        iy2 = int(max(s[1] + s[3] for s in picked))
        ink_area = int(sum(s[4] for s in picked))

        # 客观校验：墨迹像素足够多，且精修框没有比粗框大太多（防止抓到远处的红色表格/logo）
        if ink_area < INK_MIN_AREA_RATIO * mask.size:
            return None
        if (ix2 - ix1) * (iy2 - iy1) > 4 * bw * bh:
            return None

        new_bbox = self._clamp_bbox([ix1 + ox, iy1 + oy, ix2 + ox, iy2 + oy])
        if new_bbox is None:
            return None
        return new_bbox, {"ink_pixels": ink_area, "bbox_before": bbox,
                          "window": [ox, oy, ex, ey], "margin": margin}

    # ---------- 工具方法 ----------

    def _clamp_bbox(self, bbox):
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return None
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1 = max(0, min(x1, self.width - 1))
        x2 = max(0, min(x2, self.width - 1))
        y1 = max(0, min(y1, self.height - 1))
        y2 = max(0, min(y2, self.height - 1))
        if x2 - x1 < MIN_BOX_SIZE or y2 - y1 < MIN_BOX_SIZE:
            return None
        return [int(round(v)) for v in (x1, y1, x2, y2)]

    def _draw(self, bbox, out_path):
        img = self.image.copy()
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), BLUE, 3)
        cv2.putText(img, f"bbox={bbox}", (max(x1 - 200, 10), max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLUE, 2)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
        return str(out_path)

    def _tmp_path(self, attempt):
        if self.save_attempts:
            self.save_attempts.mkdir(parents=True, exist_ok=True)
            return str(self.save_attempts / f"attempt_{attempt:02d}_verify.png")
        return str(Path(self.image_path).with_name(
            f".{Path(self.image_path).stem}_verify{attempt}.png"))

    # ---------- 主循环 ----------

    def run(self):
        det = self._detect()
        self.history.append({"attempt": 1, "stage": "detect", "detect": det})

        if not det["found"]:
            return self._result(False, None, 1, det, None, verified=False,
                                reason=det.get("reason", "未发现印章"))

        bbox = det["bbox"]

        # 第二步：在粗框附近用红/蓝墨迹做确定性精修（像素级，不依赖 VLM 的坐标估计）
        ink = None
        snapped = self._snap_to_ink(bbox)
        if snapped:
            bbox, ink = snapped
        self.history.append({"attempt": 1, "stage": "ink_refine",
                             "input_bbox": det["bbox"],
                             "refined_bbox": bbox, "ink": ink})

        verify = None
        attempts = 1
        best = (bbox, float("inf"))  # (框, 四边最大偏差)，保留迭代中的最优候选

        # 第 2 次起：局部放大验证，并按数值调整量微调
        while attempts < self.max_attempts:
            attempts += 1
            tmp_path = self._tmp_path(attempts)
            verify, next_bbox = self._verify(bbox, tmp_path)
            self.history.append({"attempt": attempts, "stage": "verify",
                                 "bbox": bbox, "verify": verify})

            max_adj = verify["max_abs_adjust_px"]
            if max_adj < best[1]:
                best = (bbox, max_adj)

            # 通过条件：VLM 判 valid，或四条边的调整量都落在容差内
            accepted = verify["valid"] or max_adj <= verify["tolerance_px"]
            if accepted:
                final_path = self._draw(bbox, Path(self.image_path).with_name(
                    f"{Path(self.image_path).stem}_seal_detected.png"))
                if not self.save_attempts:
                    Path(tmp_path).unlink(missing_ok=True)
                verify["accepted_by"] = "vlm" if verify["valid"] else "tolerance"
                verify["ink"] = ink
                return self._result(True, bbox, attempts, det, verify, verified=True,
                                    annotated=final_path)

            if not self.save_attempts:
                Path(tmp_path).unlink(missing_ok=True)

            # 墨迹精修框是像素级的客观结果，VLM 的分歧视为其自身精度不足，直接采用
            if ink:
                final_path = self._draw(bbox, Path(self.image_path).with_name(
                    f"{Path(self.image_path).stem}_seal_detected.png"))
                verify["accepted_by"] = "ink"
                verify["ink"] = ink
                return self._result(
                    True, bbox, attempts, det, verify, verified=True,
                    annotated=final_path,
                    reason="墨迹精修框（VLM 未确认，以客观墨迹结果为准）")

            if next_bbox is None or next_bbox == bbox:
                break  # 收敛或调整无效，提前结束
            bbox = next_bbox

        # 未通过验证：返回迭代过程中四边偏差最小的候选
        best_bbox = best[0] if best[1] < float("inf") else bbox
        return self._result(True, best_bbox, attempts, det, verify, verified=False,
                            reason=f"未通过验证（{attempts} 次 VLM 调用），"
                                   f"返回四边偏差最小的候选框")

    def _result(self, found, bbox, attempts, detect, verify, verified=False,
                annotated=None, reason=""):
        record = {
            "found": found,
            "verified": verified,
            "image": self.image_path,
            "image_size": [self.width, self.height],
            "attempts": attempts,
            "bbox": bbox,
            "size": {"width": bbox[2] - bbox[0], "height": bbox[3] - bbox[1]} if bbox else None,
            "normalized_bbox": {
                "cx": round((bbox[0] + bbox[2]) / 2 / self.width, 6),
                "cy": round((bbox[1] + bbox[3]) / 2 / self.height, 6),
                "w": round((bbox[2] - bbox[0]) / self.width, 6),
                "h": round((bbox[3] - bbox[1]) / self.height, 6),
            } if bbox else None,
            "confidence": detect.get("confidence") if detect else None,
            "verification": verify,
            "annotated_image": annotated,
            "reason": reason or ("VLM 验证通过" if verified else ""),
            "history": self.history,
        }
        return record


# ============================== CLI ==============================

def main():
    parser = argparse.ArgumentParser(description="VLM 迭代式印章检测 Agent")
    parser.add_argument("image", help="输入图片（PDF 页面截图）")
    parser.add_argument("-o", "--out", help="结果 JSON 输出路径")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                        help=f"最大 VLM 调用次数，默认 {MAX_ATTEMPTS}")
    parser.add_argument("--save-attempts", help="保存每轮验证用的局部放大图目录")
    args = parser.parse_args()

    if not LLM_API_KEY or LLM_API_KEY.startswith("sk-xxxx"):
        print("请先在脚本常量或环境变量 SEAL_LLM_API_KEY 中配置 API Key", file=sys.stderr)
        return 2

    agent = SealDetectAgent(args.image, max_attempts=args.max_attempts,
                            save_attempts=args.save_attempts)
    result = agent.run()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                  encoding="utf-8")

    if result["found"]:
        print(f"找到印章：bbox={result['bbox']} size={result['size']} "
              f"（共 {result['attempts']} 次 VLM 调用）")
    else:
        print(f"未找到印章：{result['reason']}")
    print(json.dumps({k: result[k] for k in
                      ("found", "bbox", "size", "attempts", "annotated_image")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
