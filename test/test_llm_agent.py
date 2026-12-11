#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 VLM SealDetectAgent 在三个验证数据集上做印章检测评估（多线程并发）。

三个数据集（位于 validation-dataset/ 下）：
1. synthetic-stamped-documents
   - 图片 *.jpg + metadata.jsonl（stamps[].bbox 为像素坐标）
2. Kaggle-StaVer_Stamp-Verification_Dataset
   - 同名 *.png + *.json（stamps[].bbox 为像素坐标）
3. ai-generated_pdfs
   - 同名 *.pdf + *.json（page/x/y/width/height，point 坐标、原点左下）

流程：读取每个样本的图片（或渲染 PDF 印章所在页）与 GT 框 -> 运行 Agent 检测
     -> 计算 best-match IoU、统计每次 LLM 请求耗时与每图请求次数 -> 写结果与汇总。

多线程：每个数据集用 ThreadPoolExecutor 并发跑样本（LLM 调用为 I/O 密集，
并发可大幅缩短总耗时）。每次请求耗时用 thread-local 记录，互不干扰。

用法：
    python3 test_llm_agent.py --per-dataset 30 --workers 8   # 每数据集 30 张、8 并发
    python3 test_llm_agent.py --per-dataset 2                # 每数据集 2 张（调试）
    python3 test_llm_agent.py --datasets ai-generated_pdfs
"""

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import cv2
import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "methods" / "llm"))

import seal_detect_agent as sda  # noqa: E402
from seal_detect_agent import SealDetectAgent  # noqa: E402

VAL_DIR = ROOT / "validation-dataset"

BLUE = (255, 0, 0)  # BGR，检测框
RED = (0, 0, 255)   # BGR，GT 框


# ------------------------- 工具函数 -------------------------

def render_page(pdf_path, page_num, dpi):
    """把 PDF 指定页渲染为 BGR ndarray。"""
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    doc.close()
    return img


def clamp_bbox(bbox, iw, ih):
    """把 bbox 裁剪到图像范围内；无效返回 None。"""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), iw - 1))
    y1 = max(0, min(int(y1), ih - 1))
    x2 = max(0, min(int(x2), iw - 1))
    y2 = max(0, min(int(y2), ih - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def calc_iou(a, b):
    if a is None or b is None:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_iou(det_bboxes, gt_bboxes):
    """检测框与 GT 框之间的最佳匹配 IoU。"""
    if not det_bboxes or not gt_bboxes:
        return 0.0
    return max(calc_iou(d, g) for d in det_bboxes for g in gt_bboxes)


# ------------------------- 三个数据集加载器 -------------------------

def load_synthetic(data_dir, dpi):
    """synthetic-stamped-documents：jpg + metadata.jsonl。"""
    meta = [json.loads(l) for l in (data_dir / "metadata.jsonl").read_text().splitlines() if l.strip()]
    for rec in meta:
        img = cv2.imread(str(data_dir / rec["file_name"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(s["bbox"], iw, ih) for s in rec["stamps"]) if b is not None]
        yield rec["file_name"], img, gt_bboxes


def load_kaggle(data_dir, dpi):
    """Kaggle：同名 png + json。"""
    for jf in sorted(data_dir.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = cv2.imread(str(data_dir / rec["image"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_bboxes = [b for b in (clamp_bbox(s["bbox"], iw, ih) for s in rec["stamps"]) if b is not None]
        yield jf.stem, img, gt_bboxes


def load_ai_pdfs(data_dir, dpi):
    """ai-generated_pdfs：同名 pdf + json。"""
    for pf in sorted(data_dir.glob("*.pdf")):
        jf = pf.with_suffix(".json")
        if not jf.exists():
            continue
        rec = json.loads(jf.read_text(encoding="utf-8"))
        img = render_page(pf, rec["page"], dpi)
        ih, iw = img.shape[:2]

        page_w, page_h = rec["coordinate"]["page_size"]
        sx, sy = iw / page_w, ih / page_h
        cx = (rec["x"] + rec["width"] / 2) * sx
        cy = (page_h - (rec["y"] + rec["height"] / 2)) * sy
        w, h = rec["width"] * sx, rec["height"] * sy
        gt_bboxes = [[int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]]
        gt_bboxes = [b for b in (clamp_bbox(b, iw, ih) for b in gt_bboxes) if b is not None]
        yield pf.stem, img, gt_bboxes


LOADERS = {
    "synthetic-stamped-documents": load_synthetic,
    "Kaggle-StaVer_Stamp-Verification_Dataset": load_kaggle,
    "ai-generated_pdfs": load_ai_pdfs,
}


# ------------------------- 单样本处理（线程内执行） -------------------------

def process_sample(args, ds_name, ds_out, sid, img, gt_bboxes):
    ih, iw = img.shape[:2]
    sample_dir = ds_out / sid
    sample_dir.mkdir(parents=True, exist_ok=True)
    page_path = sample_dir / "page.png"
    cv2.imwrite(str(page_path), img)

    sda.reset_request_times()
    t0 = time.perf_counter()
    try:
        agent = SealDetectAgent(page_path, max_attempts=args.max_attempts)
        result = agent.run()
        error = None
    except Exception as exc:  # noqa: BLE001
        result = None
        error = f"{type(exc).__name__}: {exc}"
    total_ms = (time.perf_counter() - t0) * 1000
    request_times = sda.get_request_times()

    det_bbox = result["bbox"] if result else None
    iou_val = best_iou([det_bbox] if det_bbox else [], gt_bboxes)
    found = bool(result and result.get("found"))
    attempts = (result.get("attempts") if result else 0) or 0

    # 标注图：蓝框=检测，红框=GT
    compare = cv2.imread(str(page_path))
    if det_bbox:
        cv2.rectangle(compare, (det_bbox[0], det_bbox[1]), (det_bbox[2], det_bbox[3]), BLUE, 3)
        cv2.putText(compare, "DET", (det_bbox[0], max(det_bbox[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLUE, 2)
    for g in gt_bboxes:
        cv2.rectangle(compare, (g[0], g[1]), (g[2], g[3]), RED, 3)
        cv2.putText(compare, "GT", (g[0], max(g[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2)
    cv2.putText(compare, f"IoU={iou_val:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.imwrite(str(sample_dir / "compare.png"), compare)

    rec = {
        "dataset": ds_name,
        "sample": sid,
        "image_size": [iw, ih],
        "gt_bboxes": [list(b) for b in gt_bboxes],
        "det_bbox": list(det_bbox) if det_bbox else None,
        "found": found,
        "attempts": attempts,
        "best_iou": round(iou_val, 4),
        "correct": iou_val >= 0.8,
        "request_times_ms": [round(t, 1) for t in request_times],
        "total_elapsed_ms": round(total_ms, 1),
        "error": error,
    }
    (sample_dir / "result.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


# ------------------------- 评估主流程 -------------------------

def run_dataset(ds_name, data_dir, args):
    ds_out = args.out_dir / ds_name
    ds_out.mkdir(parents=True, exist_ok=True)

    # 先按需收集样本（默认全部；--per-dataset > 0 时每数据集取前 N 张）
    samples = []
    for sid, img, gt_bboxes in LOADERS[ds_name](data_dir, args.dpi):
        samples.append((sid, img, gt_bboxes))
        if args.per_dataset > 0 and len(samples) >= args.per_dataset:
            break

    per_image = []
    print(f"\n===== 数据集 {ds_name}（{len(samples)} 张，{args.workers} 并发） =====", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_sample, args, ds_name, ds_out, sid, img, gt_bboxes)
                   for sid, img, gt_bboxes in samples]
        for fut in concurrent.futures.as_completed(futures):
            rec = fut.result()
            per_image.append(rec)
            req = [int(t) for t in rec["request_times_ms"]]
            print(f"{ds_name}/{rec['sample']}  IoU={rec['best_iou']:.3f}  "
                  f"found={rec['found']}  attempts={rec['attempts']}  req={req}ms",
                  flush=True)

    # 汇总
    ious = [p["best_iou"] for p in per_image]
    reqs = [t for p in per_image for t in p["request_times_ms"]]
    attempts_list = [p["attempts"] for p in per_image]
    total = len(per_image)
    summary = {
        "dataset": ds_name,
        "total": total,
        "found": sum(1 for p in per_image if p["found"]),
        "mean_iou": round(sum(ious) / total, 4) if total else 0.0,
        "acc_iou_0.8": round(sum(1 for v in ious if v >= 0.8) / total, 4) if total else 0.0,
        "succ_iou_0.8": sum(1 for v in ious if v >= 0.8),
        "total_requests": sum(attempts_list),
        "mean_requests_per_image": round(sum(attempts_list) / total, 3) if total else 0.0,
        "request_mean_ms": round(sum(reqs) / len(reqs), 1) if reqs else 0.0,
        "request_min_ms": round(min(reqs), 1) if reqs else 0.0,
        "request_max_ms": round(max(reqs), 1) if reqs else 0.0,
        "mean_total_ms_per_image": round(sum(p["total_elapsed_ms"] for p in per_image) / total, 1) if total else 0.0,
    }
    (ds_out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="用 VLM Agent 在三个数据集上评估印章检测（多线程）")
    parser.add_argument("--data-root", type=Path, default=VAL_DIR)
    parser.add_argument("--datasets", type=str, default="all",
                        help="逗号分隔的数据集名，或 all")
    parser.add_argument("--out-dir", type=Path, default=HERE / "llm_agent_results")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--per-dataset", "--limit", dest="per_dataset", type=int, default=0,
                        help="每个数据集处理的样本数，0 表示全部")
    parser.add_argument("--workers", type=int, default=8, help="并发线程数")
    parser.add_argument("--max-attempts", type=int, default=10,
                        help="Agent 单图最大 VLM 调用次数")
    args = parser.parse_args()

    if args.datasets == "all":
        datasets = list(LOADERS.keys())
    else:
        datasets = [d for d in args.datasets.split(",") if d]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for ds_name in datasets:
        data_dir = args.data_root / ds_name
        if not data_dir.exists():
            print(f"跳过：目录不存在 {data_dir}", flush=True)
            continue
        all_summaries[ds_name] = run_dataset(ds_name, data_dir, args)

    if all_summaries:
        (args.out_dir / "summary.json").write_text(
            json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n==== LLM Agent 评估汇总（按数据集） ====")
        for ds_name, s in all_summaries.items():
            print(f"\n【{ds_name}】")
            print(f"  样本数           : {s['total']}")
            print(f"  检出 found       : {s['found']}/{s['total']}")
            print(f"  mean IoU         : {s['mean_iou']:.4f}")
            print(f"  IoU>=0.8 正确率  : {s['acc_iou_0.8']*100:.1f}% ({s['succ_iou_0.8']}/{s['total']})")
            print(f"  总请求次数       : {s['total_requests']}")
            print(f"  平均每图请求次数 : {s['mean_requests_per_image']:.2f}")
            print(f"  单次请求耗时     : mean={s['request_mean_ms']}ms "
                  f"min={s['request_min_ms']}ms max={s['request_max_ms']}ms")
            print(f"  平均每图总耗时   : {s['mean_total_ms_per_image']}ms")
        print(f"\n结果目录：{args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
