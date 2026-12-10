#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PP-DocLayout_plus-L（DETR 架构版面检测，20 类含 seal）印章检测。

用法：
    python3 pp_doclayout_plus_l.py page.png -o result.json --annotated page_det.png
"""

import sys

from PIL import Image

import _common

MODEL_NAME = "PP-DocLayout_plus-L"
PADDLE_NAME = "PP-DocLayout_plus-L"
MODEL_DIR = _common.load_model_dir() / "PP-DocLayout_plus-L"


def main():
    parser = _common.build_parser(MODEL_NAME)
    args = parser.parse_args()

    t0 = _common.timer()
    detects, _, total = _common.run_paddlex_layout(
        PADDLE_NAME, MODEL_DIR, args.image, args.threshold)
    size = Image.open(args.image).size
    elapsed = (_common.timer() - t0) * 1000

    record = _common.make_record(MODEL_NAME, args.image, size, args.threshold,
                                 detects, elapsed)
    record["total_boxes"] = total
    record["seal_label"] = "seal"
    _common.finish(args, record, args.image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
