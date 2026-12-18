#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并发评估 20 种印章提取算法（含后处理）在三个验证数据集上的效果。

与 run_evaluation.py 的区别：
- 始终启用按算法分别配置的后处理（methods/py_algorithms/postprocess.py）
- 只输出每个样本的 JSON 结果（<数据集>/<算法>/<样本>.json），不再保存标注图
- 每个 JSON 额外记录该算法在本样本上的耗时（毫秒，elapsed_ms）
- 使用多进程并发（按样本切分任务，每个 worker 处理一张图上的全部 20 种算法）

输出目录结构（默认 results_pp/）：
    results_pp/
    ├── summary.json                         # 全局汇总
    ├── synthetic-stamped-documents/
    │   ├── summary.json
    │   └── <算法>/<样本>.json
    ├── Kaggle-StaVer_Stamp-Verification_Dataset/
    │   └── ...
    └── ai-generated_pdfs/
        └── ...

用法：
    python3 run_parallel_eval.py
    python3 run_parallel_eval.py --workers 12 --limit 5
    python3 run_parallel_eval.py --datasets synthetic-stamped-documents
"""

import argparse
import importlib
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ALGO_DIR = ROOT / "methods" / "py_algorithms"
VAL_DIR = ROOT / "validation-dataset"
SEAL_DIR = ROOT / "dataset" / "ai-generate-seal-pdfs" / "seal-for-pdf"
sys.path.insert(0, str(ALGO_DIR))
import postprocess  # noqa: E402  (methods/py_algorithms/postprocess.py)

ALGOS = [
    "hsv_red", "hsv_blue", "hsv_multi", "rgb_threshold", "lab_color",
    "gray_threshold", "adaptive_threshold", "otsu", "connected_components",
    "contour_detection", "hough_circle", "hough_ellipse", "hough_line",
    "polygon_approx", "morphological", "watershed", "grabcut",
    "template_matching", "orb", "sift",
]
MATCH_ALGOS = {"template_matching", "orb", "sift"}
# 慢算法在大图上降采样后再检测（与原评估保持一致）
DOWNSCALE = {"grabcut": 500, "hough_circle": 800, "connected_components": 800}

DS_SYNTHETIC = "synthetic-stamped-documents"
DS_KAGGLE = "Kaggle-StaVer_Stamp-Verification_Dataset"
DS_AIGEN = "ai-generated_pdfs"
DATASETS = [DS_SYNTHETIC, DS_KAGGLE, DS_AIGEN]


def parse_args():
    parser = argparse.ArgumentParser(description="并发评估 20 种印章提取算法（含后处理）")
    parser.add_argument("--datasets", type=str, default="all",
                        help="逗号分隔的数据集名，或 all")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_pp",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="PDF 页面渲染分辨率")
    parser.add_argument("--min-area", type=int, default=100,
                        help="忽略检测 mask 中小于该像素面积的连通域")
    parser.add_argument("--max-det", type=int, default=5,
                        help="每个样本最多记录的检测框数量")
    parser.add_argument("--limit", type=int, default=0,
                        help="每个数据集只处理前 N 个样本，0 表示全部")
    parser.add_argument("--workers", type=int, default=0,
                        help="并发进程数，0 表示按 CPU 核数")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 图像 / 框工具
# ---------------------------------------------------------------------------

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


def mask_to_bboxes(mask, min_area, max_det):
    """从 mask 提取连通域外接矩形，按面积降序取前 max_det 个。"""
    mask = np.uint8(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((int(x), int(y), int(x + w), int(y + h)))
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:max_det]


def calc_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_iou(det_bboxes, gt_bboxes):
    if not det_bboxes or not gt_bboxes:
        return 0.0
    return max(calc_iou(d, g) for d in det_bboxes for g in gt_bboxes)


def crop_template(img, gt_bboxes):
    """从第一个 GT 框裁剪模板（用于没有独立模板图的数据集）。"""
    if not gt_bboxes:
        return None
    ih, iw = img.shape[:2]
    b = clamp_bbox(gt_bboxes[0], iw, ih)
    if b is None:
        return None
    return img[b[1]:b[3], b[0]:b[2]].copy()


def run_algo(name, img, template):
    """调用算法模块的 detect，对慢算法先降采样再上采样 mask。"""
    mod = importlib.import_module(name)
    if name in MATCH_ALGOS:
        return mod.detect(img, template)
    max_dim = DOWNSCALE.get(name)
    if max_dim:
        h, w = img.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            small = cv2.resize(img, (int(w * scale), int(h * scale)))
            mask = mod.detect(small)
            return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mod.detect(img)


# ---------------------------------------------------------------------------
# 样本列表（主进程只枚举轻量元数据，图像加载在 worker 内完成）
# ---------------------------------------------------------------------------

def make_specs(ds_name, data_dir, limit):
    specs = []
    if ds_name == DS_SYNTHETIC:
        meta = data_dir / "metadata.jsonl"
        for line in meta.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            specs.append({
                "sample": Path(rec["file_name"]).stem,
                "file_name": rec["file_name"],
                "stamps": rec["stamps"],
            })
    elif ds_name == DS_KAGGLE:
        for jf in sorted(data_dir.glob("*.json")):
            rec = json.loads(jf.read_text(encoding="utf-8"))
            specs.append({
                "sample": jf.stem,
                "image": rec["image"],
                "stamps": rec["stamps"],
            })
    elif ds_name == DS_AIGEN:
        for pf in sorted(data_dir.glob("*.pdf")):
            jf = pf.with_suffix(".json")
            if not jf.exists():
                continue
            specs.append({
                "sample": pf.stem,
                "pdf": pf.name,
                "json": jf.name,
            })
    if limit > 0:
        specs = specs[:limit]
    return specs


# ---------------------------------------------------------------------------
# worker：处理单张图片上的 20 种算法
# ---------------------------------------------------------------------------

def _init_worker():
    # 避免每个进程内部再做多线程造成过度订阅
    cv2.setNumThreads(1)
    if str(ALGO_DIR) not in sys.path:
        sys.path.insert(0, str(ALGO_DIR))


def _load_sample(ds_name, data_dir, spec, dpi):
    """返回 (img, gt_bboxes, template, source)。"""
    if ds_name == DS_SYNTHETIC:
        img = cv2.imread(str(data_dir / spec["file_name"]))
        if img is None:
            raise RuntimeError(f"无法读取图像：{spec['file_name']}")
        ih, iw = img.shape[:2]
        gt = [list(b) for b in (clamp_bbox(s["bbox"], iw, ih) for s in spec["stamps"])
              if b is not None]
        return img, gt, crop_template(img, gt), spec["file_name"]

    if ds_name == DS_KAGGLE:
        img = cv2.imread(str(data_dir / spec["image"]))
        if img is None:
            raise RuntimeError(f"无法读取图像：{spec['image']}")
        ih, iw = img.shape[:2]
        gt = [list(b) for b in (clamp_bbox(s["bbox"], iw, ih) for s in spec["stamps"])
              if b is not None]
        return img, gt, crop_template(img, gt), spec["image"]

    # ai-generated_pdfs
    rec = json.loads((data_dir / spec["json"]).read_text(encoding="utf-8"))
    img = render_page(data_dir / spec["pdf"], rec["page"], dpi)
    ih, iw = img.shape[:2]
    page_w, page_h = rec["coordinate"]["page_size"]
    sx, sy = iw / page_w, ih / page_h
    cx = (rec["x"] + rec["width"] / 2) * sx
    cy = (page_h - (rec["y"] + rec["height"] / 2)) * sy
    w, h = rec["width"] * sx, rec["height"] * sy
    gt = [[int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]]
    gt = [list(b) for b in (clamp_bbox(b, iw, ih) for b in gt) if b is not None]
    seal_image = rec.get("seal_image")
    template = cv2.imread(str(SEAL_DIR / seal_image)) if seal_image else None
    return img, gt, template, spec["pdf"]


def _process_sample(task):
    """处理单个样本上的 20 种算法，并写入每个算法的同名 JSON。

    返回 {"dataset", "sample", "error", "results": [{algo, iou, detected, elapsed_ms}, ...]}
    """
    ds_name, data_dir_str, spec, out_dir_str, params = task
    data_dir = Path(data_dir_str)
    out_dir = Path(out_dir_str)
    sid = spec["sample"]
    min_area = params["min_area"]
    max_det = params["max_det"]
    dpi = params["dpi"]

    try:
        img, gt_bboxes, template, source = _load_sample(ds_name, data_dir, spec, dpi)
    except Exception as exc:  # noqa: BLE001
        return {"dataset": ds_name, "sample": sid, "error": f"load: {exc}", "results": []}

    ih, iw = img.shape[:2]
    results = []

    for algo in ALGOS:
        algo_dir = out_dir / ds_name / algo
        algo_dir.mkdir(parents=True, exist_ok=True)

        error = None
        t0 = time.perf_counter()
        try:
            if algo in MATCH_ALGOS and template is None:
                det_bboxes = []
            else:
                mask = run_algo(algo, img, template)
                mask = postprocess.postprocess(algo, mask, img)
                det_bboxes = mask_to_bboxes(mask, min_area, max_det)
        except Exception as exc:  # noqa: BLE001
            det_bboxes = []
            error = str(exc)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        iou_val = round(best_iou(det_bboxes, gt_bboxes), 4)
        rec = {
            "dataset": ds_name,
            "algo": algo,
            "sample": sid,
            "source_file": source,
            "image_size": [iw, ih],
            "gt_bboxes": [list(b) for b in gt_bboxes],
            "det_bboxes": [list(b) for b in det_bboxes],
            "best_iou": iou_val,
            "elapsed_ms": elapsed_ms,
        }
        if error:
            rec["error"] = error
        (algo_dir / f"{sid}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

        results.append({
            "algo": algo,
            "iou": iou_val,
            "detected": bool(det_bboxes),
            "elapsed_ms": elapsed_ms,
            "error": bool(error),
        })

    return {"dataset": ds_name, "sample": sid, "error": None, "results": results}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _empty_ds_summary():
    return {
        "total_samples": 0,
        "algorithms": {
            algo: {"ious": [], "times": [], "detected": 0, "errors": 0}
            for algo in ALGOS
        },
    }


def _finalize_ds_summary(summary):
    out = {"total_samples": summary["total_samples"], "algorithms": {}}
    for algo, stat in summary["algorithms"].items():
        ious = stat["ious"]
        times = stat["times"]
        out["algorithms"][algo] = {
            "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
            "detected": stat["detected"],
            "errors": stat["errors"],
            "total": len(ious),
            "mean_ms": round(sum(times) / len(times), 2) if times else 0.0,
            "median_ms": round(float(statistics.median(times)), 2) if times else 0.0,
        }
    return out


def main():
    args = parse_args()
    t_start = time.perf_counter()

    if args.datasets == "all":
        datasets = list(DATASETS)
    else:
        datasets = [d for d in args.datasets.split(",") if d]
        for d in datasets:
            if d not in DATASETS:
                raise SystemExit(f"未知数据集：{d}，可选：{DATASETS}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 预先创建数据集与算法目录
    tasks = []
    summaries = {}
    for ds_name in datasets:
        data_dir = VAL_DIR / ds_name
        if not data_dir.exists():
            print(f"[跳过] 目录不存在：{data_dir}")
            continue
        specs = make_specs(ds_name, data_dir, args.limit)
        summaries[ds_name] = _empty_ds_summary()
        summaries[ds_name]["total_samples"] = len(specs)
        (args.out_dir / ds_name).mkdir(parents=True, exist_ok=True)
        for algo in ALGOS:
            (args.out_dir / ds_name / algo).mkdir(parents=True, exist_ok=True)
        for spec in specs:
            tasks.append((ds_name, str(data_dir), spec, str(args.out_dir), {
                "dpi": args.dpi, "min_area": args.min_area, "max_det": args.max_det,
            }))

    if not tasks:
        print("没有可处理的样本")
        return

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 4)
    workers = min(workers, len(tasks))
    print(f"数据集：{list(summaries.keys())}")
    print(f"样本数：{len(tasks)}，算法：{len(ALGOS)} 种，并发进程：{workers}")
    print(f"输出目录：{args.out_dir}")

    done = 0
    failed = 0
    total = len(tasks)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        future_map = {ex.submit(_process_sample, t): t for t in tasks}
        for fut in as_completed(future_map):
            done += 1
            ds_name = future_map[fut][0]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[错误] {ds_name} 任务异常：{exc}")
                continue
            if res.get("error"):
                failed += 1
                print(f"[错误] {res['dataset']}/{res['sample']}: {res['error']}")
            ds_sum = summaries[res["dataset"]]
            for r in res.get("results", []):
                st = ds_sum["algorithms"][r["algo"]]
                st["ious"].append(r["iou"])
                st["times"].append(r["elapsed_ms"])
                if r["detected"]:
                    st["detected"] += 1
                if r["error"]:
                    st["errors"] += 1
            if done % 10 == 0 or done == total:
                elapsed = time.perf_counter() - t_start
                print(f"[进度] {done}/{total}  已用时 {elapsed:.1f}s  "
                      f"({done / max(elapsed, 1e-6):.1f} 样本/s)", flush=True)

    # 汇总
    global_summary = {
        "datasets": {},
        "algorithms": ALGOS,
        "workers": workers,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    for ds_name, raw in summaries.items():
        final = _finalize_ds_summary(raw)
        global_summary["datasets"][ds_name] = final
        (args.out_dir / ds_name / "summary.json").write_text(
            json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"\n==== {ds_name} 汇总（按 mean_iou 降序） ====")
        for algo, stat in sorted(final["algorithms"].items(),
                                 key=lambda kv: -kv[1]["mean_iou"]):
            print(f"{algo:22s} mean_iou={stat['mean_iou']:.4f} "
                  f"detected={stat['detected']}/{stat['total']} "
                  f"mean_ms={stat['mean_ms']:.2f} median_ms={stat['median_ms']:.2f}")

    (args.out_dir / "summary.json").write_text(
        json.dumps(global_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：{done} 样本，失败 {failed}，总耗时 "
          f"{global_summary['elapsed_seconds']:.1f}s")
    print(f"全局汇总已写入：{args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
