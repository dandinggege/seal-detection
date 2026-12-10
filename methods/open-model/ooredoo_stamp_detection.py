#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ooredoo Stamp Detection（YOLOS-small，单类 stamp）印章检测。

用法：
    python3 ooredoo_stamp_detection.py page.png -o result.json --annotated page_det.png
"""

import sys

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

import _common

MODEL_NAME = "Ooredoo Stamp Detection"
MODEL_DIR = _common.load_model_dir() / "ooredoo-stamp-detection"


def main():
    parser = _common.build_parser(MODEL_NAME)
    args = parser.parse_args()

    t0 = _common.timer()
    processor = AutoImageProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForObjectDetection.from_pretrained(
        str(MODEL_DIR), local_files_only=True).eval()

    img = Image.open(args.image).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    results = processor.post_process_object_detection(
        outputs, threshold=args.threshold,
        target_sizes=torch.tensor([img.size[::-1]]))[0]

    detects = []
    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        label = model.config.id2label.get(int(label_id), str(int(label_id)))
        detects.append((label, float(score), box.tolist()))
    elapsed = (_common.timer() - t0) * 1000

    record = _common.make_record(MODEL_NAME, args.image, img.size, args.threshold,
                                 detects, elapsed)
    _common.finish(args, record, args.image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
