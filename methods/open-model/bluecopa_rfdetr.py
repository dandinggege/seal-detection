#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BlueCopa RF-DETR（印章 / 签名 / 复选框）印章检测。

注意：
1. 仓库 config.json 记录 4 类（stamp / signature / checkbox_checked / checkbox_unchecked），
   但 checkpoint 的分类头实际只有 3 类（4 行 = 3 类 + 背景），因此这里按 num_classes=3 加载。
   实测 class 1 为印章，故默认 --seal-class-id 1，可用 --class-names 自定义类别名。
2. 该模型训练分辨率为 560，直接在 150dpi 的整页截图上推理会漏检；
   默认把推理分辨率提高到 --shape 1120（需为 56 的整数倍），可显著改善。

用法：
    python3 bluecopa_rfdetr.py page.png -o result.json --annotated page_det.png
    python3 bluecopa_rfdetr.py page.png --shape 784 --threshold 0.2
"""

import os
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from PIL import Image  # noqa: E402
from rfdetr import from_checkpoint  # noqa: E402

import _common  # noqa: E402

MODEL_NAME = "BlueCopa RF-DETR"
MODEL_DIR = _common.load_model_dir() / "bluecopa-rf-detr-stamp-signature-detector"
CKPT = MODEL_DIR / "checkpoint_best_ema.pth"
NUM_CLASSES = 3  # checkpoint 分类头行数 - 1（背景）


def main():
    parser = _common.build_parser(MODEL_NAME, default_threshold=0.3)
    parser.add_argument("--shape", type=int, default=1120,
                        help="推理分辨率（正方形边长，需为 56 的整数倍），默认 1120；0 表示用模型默认 560")
    parser.add_argument("--class-names", default="",
                        help="逗号分隔的类别名，留空则输出 class_<id>")
    parser.add_argument("--seal-class-id", type=int, default=1,
                        help="视为印章的类别 id，默认 1（实测）")
    args = parser.parse_args()

    class_names = [s.strip() for s in args.class_names.split(",") if s.strip()]

    t0 = _common.timer()
    model = from_checkpoint(str(CKPT), num_classes=NUM_CLASSES)
    img = Image.open(args.image).convert("RGB")
    det = model.predict(img, threshold=args.threshold,
                        shape=(args.shape, args.shape) if args.shape else None)

    all_detects, seal_detects = [], []
    for box, score, cls_id in zip(det.xyxy, det.confidence, det.class_id):
        cls_id = int(cls_id)
        label = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        item = (label, float(score), [float(v) for v in box])
        all_detects.append(item)
        if cls_id == args.seal_class_id:
            seal_detects.append(item)
    elapsed = (_common.timer() - t0) * 1000

    record = _common.make_record(MODEL_NAME, args.image, img.size, args.threshold,
                                 seal_detects, elapsed)
    record["class_names"] = class_names
    record["seal_class_id"] = args.seal_class_id
    record["inference_shape"] = args.shape
    record["detections"] = [
        {"label": lb, "score": round(sc, 4),
         "bbox": [round(float(v), 2) for v in bx]}
        for lb, sc, bx in all_detects
    ]
    _common.finish(args, record, args.image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
