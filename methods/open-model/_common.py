#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""六个开源模型脚本的公共工具：统一参数、输出格式与结果可视化。"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2

# 模型根目录：methods/open-model/ -> seal-detection/open_models
MODEL_ROOT = Path(__file__).resolve().parents[2] / "open_models"

BLUE = (255, 0, 0)  # BGR，检测框颜色


def build_parser(model_name, default_threshold=0.5):
    parser = argparse.ArgumentParser(description=f"{model_name} 印章检测")
    parser.add_argument("image", help="输入图片（PDF 页面截图）路径")
    parser.add_argument("-o", "--out", help="输出 JSON 路径，默认只打印到终端")
    parser.add_argument("--annotated", help="输出标注图（蓝框）路径")
    parser.add_argument("--threshold", type=float, default=default_threshold,
                        help=f"置信度阈值，默认 {default_threshold}")
    return parser


def make_record(model_name, image_path, image_size, threshold, detects, elapsed_ms):
    """把 [(label, score, [x1, y1, x2, y2]), ...] 组装成标准输出结构。"""
    seals = []
    for label, score, box in detects:
        x1, y1, x2, y2 = [float(v) for v in box]
        seals.append({
            "label": label,
            "score": round(float(score), 4),
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "center": [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)],
        })
    return {
        "model": model_name,
        "image": str(image_path),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "threshold": threshold,
        "seal_count": len(seals),
        "seals": seals,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def save_annotated(image_path, seals, out_path, title):
    img = cv2.imread(str(image_path))
    for item in seals:
        x1, y1, x2, y2 = [int(v) for v in item["bbox"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), BLUE, 3)
        cv2.putText(img, f'{item["label"]} {item["score"]:.3f}', (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLUE, 2)
    cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def finish(args, record, image_path):
    """统一输出：写 JSON、保存标注图、打印摘要。"""
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    if args.annotated:
        title = f'{record["model"]}  seals={record["seal_count"]}'
        save_annotated(image_path, record["seals"], args.annotated, title)
        print(f"标注图：{args.annotated}")

    print(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def timer():
    return time.perf_counter()


def load_model_dir():
    return MODEL_ROOT


def run_paddlex_layout(model_name, model_dir, image_path, threshold,
                       seal_labels=("seal",)):
    """用 PaddleX 加载 PP-DocLayout 本地模型，返回印章框与总框数。"""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddlex import create_model  # 延迟导入，避免非 Paddle 脚本付启动开销

    model = create_model(model_name=model_name, model_dir=str(model_dir))
    t0 = time.perf_counter()
    results = list(model.predict(image_path))
    elapsed = (time.perf_counter() - t0) * 1000

    boxes = results[0].json["res"]["boxes"]
    detects = [(b["label"], float(b["score"]), b["coordinate"])
               for b in boxes
               if b["label"] in seal_labels and float(b["score"]) >= threshold]
    return detects, elapsed, len(boxes)
