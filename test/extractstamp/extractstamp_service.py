#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extractstamp 算法的 Python HTTP 服务。

算法逐行对齐 ``open-projects/extractstamp/extractstamp.js``：
1. HSV 红色阈值（H: 0-10 / 170-179, S>=50, V>=50）得到红色掩码
2. 把掩码区域涂成纯红，转灰度 + 高斯模糊 (5x5, sigma=2)
3. HoughCircles(dp=1, minDist=rows/6, param1=200, param2=50,
   minRadius=3%*min(rows,cols), maxRadius=50%*min(rows,cols))
4. 按半径降序取前 top_k 个圆
5. 输出框为「半径 × bbox_scale 外扩的正方形」（原项目 bbox_scale=1.2）

接口：
    GET  /health
    POST /extract?bbox_scale=1.2&top_k=6   body 为图片原始字节
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

RED_LOW_A = np.array([0, 50, 50], dtype=np.uint8)
RED_HIGH_A = np.array([10, 255, 255], dtype=np.uint8)
RED_LOW_B = np.array([170, 50, 50], dtype=np.uint8)
RED_HIGH_B = np.array([180, 255, 255], dtype=np.uint8)


def detect_red_circles(image: np.ndarray, bbox_scale: float = 1.2,
                       top_k: int = 6) -> dict:
    """对齐 extractstamp.js 的红色圆形印章检测，返回圆与裁剪框。"""
    t0 = time.perf_counter()
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask_a = cv2.inRange(hsv, RED_LOW_A, RED_HIGH_A)
    mask_b = cv2.inRange(hsv, RED_LOW_B, RED_HIGH_B)
    mask = cv2.bitwise_or(mask_a, mask_b)

    # 对应 extractStampWithColorToOpencvMat: 掩码内涂 [R,G,B,A]=[255,0,0,255]
    rgba = np.zeros((bgr.shape[0], bgr.shape[1], 4), dtype=np.uint8)
    rgba[mask > 0] = (255, 0, 0, 255)
    gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 2, 2)

    h, w = gray.shape[:2]
    min_radius = int(min(h, w) * 0.03)
    max_radius = int(min(h, w) * 0.5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1, h / 6,
        param1=200, param2=50,
        minRadius=min_radius, maxRadius=max_radius,
    )

    detected = []
    if circles is not None:
        for x, y, r in circles[0]:
            detected.append({"x": float(x), "y": float(y), "radius": float(r)})
    detected.sort(key=lambda c: -c["radius"])
    detected = detected[:top_k]

    boxes = []
    for c in detected:
        new_radius = c["radius"] * bbox_scale
        size = int(round(new_radius * 2))
        x = int(round(c["x"] - new_radius))
        y = int(round(c["y"] - new_radius))
        x = max(0, min(x, w - size))
        y = max(0, min(y, h - size))
        bw = min(size, w - x)
        bh = min(size, h - y)
        boxes.append([x, y, x + bw, y + bh])

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "image_size": [w, h],
        "bbox_scale": bbox_scale,
        "top_k": top_k,
        "red_pixels": int((mask > 0).sum()),
        "circle_count": len(detected),
        "circles": detected,
        "boxes": boxes,
        "server_ms": round(elapsed_ms, 2),
    }


def make_handler() -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: A003
            pass

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if urlparse(self.path).path == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/extract":
                self._send_json(404, {"error": "not found"})
                return
            qs = parse_qs(parsed.query)
            try:
                bbox_scale = float(qs.get("bbox_scale", ["1.2"])[0])
                top_k = int(qs.get("top_k", ["6"])[0])
            except ValueError:
                self._send_json(400, {"error": "invalid query params"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(length) if length > 0 else b""
            if not data:
                self._send_json(400, {"error": "empty body"})
                return
            buf = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if img is None:
                self._send_json(400, {"error": "cannot decode image"})
                return
            try:
                result = detect_red_circles(img, bbox_scale=bbox_scale, top_k=top_k)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": str(exc)})
                return
            self._send_json(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="extractstamp HTTP 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler())
    print(f"extractstamp service listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
