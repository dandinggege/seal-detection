#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并发评估 7 个开源模型在三个验证数据集上的印章检测效果。

模型（共 7 个）：
1. ooredoo                - Ooredoo Stamp Detection（YOLOS-small）
2. bluecopa               - BlueCopa RF-DETR
3. pp_doclayout_s         - PP-DocLayout-S（版面模型，含 seal 类）
4. pp_doclayout_m         - PP-DocLayout-M
5. pp_doclayout_plus_l    - PP-DocLayout_plus-L
6. pp_doclayout_v3        - PP-DocLayoutV3
7. pp_ocrv4_seal_det      - PP-OCRv4_server_seal_det（印章文字行检测）

输出目录（默认 test/open-models/results_7models/）：
    results_7models/
    ├── summary.json
    └── <数据集>/<模型>/<样本>.json      # 仅同类名的 JSON，不保存任何图片

每个样本 JSON 记录：
- 检测到的位置（det_bboxes、detections）
- GT 位置（gt_bboxes）与 best_iou
- elapsed_ms：该样本从开始读取/渲染到检测结束的耗时（毫秒）

用法：
    python3 run_7models_eval.py
    python3 run_7models_eval.py --models ooredoo bluecopa
    python3 run_7models_eval.py --datasets synthetic-stamped-documents --limit 5
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_ROOT = ROOT / "open_models"
VAL_DIR = ROOT / "validation-dataset"

DS_SYNTHETIC = "synthetic-stamped-documents"
DS_KAGGLE = "Kaggle-StaVer_Stamp-Verification_Dataset"
DS_AIGEN = "ai-generated_pdfs"
DATASETS = [DS_SYNTHETIC, DS_KAGGLE, DS_AIGEN]

# 模型配置
MODELS = {
    "ooredoo": {
        "kind": "ooredoo",
        "title": "Ooredoo Stamp Detection",
        "dir": "ooredoo-stamp-detection",
        "threshold": 0.5,
        "shards": 1,
    },
    "bluecopa": {
        "kind": "bluecopa",
        "title": "BlueCopa RF-DETR",
        "dir": "bluecopa-rf-detr-stamp-signature-detector",
        "threshold": 0.3,
        "shape": 1120,
        "seal_class_id": 1,
        "shards": 1,
    },
    "pp_doclayout_s": {
        "kind": "paddle",
        "title": "PP-DocLayout-S",
        "paddle_name": "PP-DocLayout-S",
        "dir": "PP-DocLayout-S",
        "threshold": 0.5,
        "shards": 1,
    },
    "pp_doclayout_m": {
        "kind": "paddle",
        "title": "PP-DocLayout-M",
        "paddle_name": "PP-DocLayout-M",
        "dir": "PP-DocLayout-M",
        "threshold": 0.5,
        "shards": 1,
    },
    "pp_doclayout_plus_l": {
        "kind": "paddle",
        "title": "PP-DocLayout_plus-L",
        "paddle_name": "PP-DocLayout_plus-L",
        "dir": "PP-DocLayout_plus-L",
        "threshold": 0.5,
        "shards": 1,
    },
    "pp_doclayout_v3": {
        "kind": "paddle",
        "title": "PP-DocLayoutV3",
        "paddle_name": "PP-DocLayoutV3",
        "dir": "PP-DocLayoutV3",
        "threshold": 0.5,
        "shards": 1,
    },
    "pp_ocrv4_seal_det": {
        "kind": "paddle_seal",
        "title": "PP-OCRv4_server_seal_det",
        "paddle_name": "PP-OCRv4_server_seal_det",
        "dir": "PP-OCRv4_server_seal_det",
        "threshold": 0.0,
        "max_candidates": 8,
        # 该模型 CPU 推理约 10s/图、单进程内存高，按原评估经验最多 2 并发
        "shards": 2,
    },
}


# ---------------------------------------------------------------------------
# 图像 / 样本工具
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
    x1 = max(0, min(int(round(x1)), iw - 1))
    y1 = max(0, min(int(round(y1)), ih - 1))
    x2 = max(0, min(int(round(x2)), iw - 1))
    y2 = max(0, min(int(round(y2)), ih - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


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


def build_specs(dataset, data_dir, limit):
    """枚举一个数据集的样本元数据列表。"""
    specs = []
    if dataset == DS_SYNTHETIC:
        for line in (data_dir / "metadata.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            specs.append({
                "sample": Path(rec["file_name"]).stem,
                "source_file": rec["file_name"],
                "file_name": rec["file_name"],
                "stamps": rec["stamps"],
            })
    elif dataset == DS_KAGGLE:
        for jf in sorted(data_dir.glob("*.json")):
            rec = json.loads(jf.read_text(encoding="utf-8"))
            specs.append({
                "sample": jf.stem,
                "source_file": rec["image"],
                "image": rec["image"],
                "stamps": rec["stamps"],
            })
    elif dataset == DS_AIGEN:
        for pf in sorted(data_dir.glob("*.pdf")):
            jf = pf.with_suffix(".json")
            if not jf.exists():
                continue
            specs.append({
                "sample": pf.stem,
                "source_file": pf.name,
                "pdf": pf.name,
                "json": jf.name,
            })
    if limit > 0:
        specs = specs[:limit]
    return specs


def load_sample(dataset, data_dir, spec, dpi):
    """加载样本，返回 (img, gt_bboxes, source)。"""
    if dataset == DS_SYNTHETIC:
        img = cv2.imread(str(data_dir / spec["file_name"]))
        if img is None:
            raise RuntimeError(f"无法读取图像：{spec['file_name']}")
        ih, iw = img.shape[:2]
        gt = [list(b) for b in (clamp_bbox(s["bbox"], iw, ih) for s in spec["stamps"])
              if b is not None]
        return img, gt, spec["file_name"]

    if dataset == DS_KAGGLE:
        img = cv2.imread(str(data_dir / spec["image"]))
        if img is None:
            raise RuntimeError(f"无法读取图像：{spec['image']}")
        ih, iw = img.shape[:2]
        gt = [list(b) for b in (clamp_bbox(s["bbox"], iw, ih) for s in spec["stamps"])
              if b is not None]
        return img, gt, spec["image"]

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
    return img, gt, spec["pdf"]


def cv_to_pil(img_bgr):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# 模型封装：detect(img_bgr, threshold) -> [(label, score, [x1,y1,x2,y2]), ...]
# ---------------------------------------------------------------------------

class OoredooDetector:
    def __init__(self, cfg):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        path = str(MODEL_ROOT / cfg["dir"])
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(
            path, local_files_only=True).eval()

    def detect(self, img_bgr, threshold):
        img = cv_to_pil(img_bgr)
        inputs = self.processor(images=img, return_tensors="pt")
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs, threshold=threshold,
            target_sizes=self.torch.tensor([img.size[::-1]]))[0]
        detects = []
        for score, label_id, box in zip(res["scores"], res["labels"], res["boxes"]):
            label = self.model.config.id2label.get(int(label_id), str(int(label_id)))
            detects.append((label, float(score), [float(v) for v in box]))
        return detects


class BluecopaDetector:
    def __init__(self, cfg):
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        from rfdetr import from_checkpoint

        self.cfg = cfg
        self.model = from_checkpoint(
            str(MODEL_ROOT / cfg["dir"] / "checkpoint_best_ema.pth"), num_classes=3)

    def detect(self, img_bgr, threshold):
        img = cv_to_pil(img_bgr)
        shape = self.cfg.get("shape") or 0
        det = self.model.predict(img, threshold=threshold,
                                 shape=(shape, shape) if shape else None)
        detects = []
        seal_cls = self.cfg["seal_class_id"]
        for box, score, cls_id in zip(det.xyxy, det.confidence, det.class_id):
            cls_id = int(cls_id)
            if cls_id != seal_cls:
                continue
            detects.append((f"class_{cls_id}", float(score), [float(v) for v in box]))
        return detects


class PaddleLayoutDetector:
    def __init__(self, cfg):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddlex import create_model

        self.model = create_model(model_name=cfg["paddle_name"],
                                  model_dir=str(MODEL_ROOT / cfg["dir"]))

    def detect(self, img_bgr, threshold):
        results = list(self.model.predict(img_bgr.copy()))
        boxes = results[0].json["res"]["boxes"]
        detects = []
        for b in boxes:
            if b["label"] != "seal":
                continue
            score = float(b["score"])
            if score < threshold:
                continue
            detects.append(("seal", score, [float(v) for v in b["coordinate"]]))
        return detects


class PaddleSealOCRDetector:
    """PP-OCRv4_server_seal_det：输出印章文字行多边形，转成外接矩形。"""

    def __init__(self, cfg):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddlex import create_model

        self.cfg = cfg
        self.model = create_model(model_name=cfg["paddle_name"],
                                  model_dir=str(MODEL_ROOT / cfg["dir"]))

    def detect(self, img_bgr, threshold):
        results = list(self.model.predict(img_bgr.copy()))
        res = results[0].json["res"]
        polys = res.get("dt_polys") or []
        scores = res.get("dt_scores") or []
        items = []
        for i, poly in enumerate(polys):
            score = float(scores[i]) if i < len(scores) else 1.0
            if score < threshold:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            items.append(("seal_text", score, [float(x1), float(y1),
                                               float(x2), float(y2)]))
        items.sort(key=lambda it: -it[1])
        max_cand = self.cfg.get("max_candidates", 8)
        return items[:max_cand]


def build_detector(key, cfg):
    kind = cfg["kind"]
    if kind == "ooredoo":
        return OoredooDetector(cfg)
    if kind == "bluecopa":
        return BluecopaDetector(cfg)
    if kind == "paddle_seal":
        return PaddleSealOCRDetector(cfg)
    return PaddleLayoutDetector(cfg)


# ---------------------------------------------------------------------------
# worker：在独立进程中加载一个模型，处理分配到该分片的样本
# ---------------------------------------------------------------------------

def run_worker(model_key, shard, num_shards, datasets, out_dir, dpi, limit,
               overwrite):
    cfg = MODELS[model_key]
    title = cfg["title"]
    print(f"[{model_key}] 加载模型 {title} ...", flush=True)
    t_load = time.perf_counter()
    detector = build_detector(model_key, cfg)
    print(f"[{model_key}] 模型加载完成，用时 {time.perf_counter() - t_load:.1f}s",
          flush=True)

    # 全局样本序号用于分片（跨数据集交错，避免某个分片全是大数据集）
    global_idx = 0
    total_done = 0
    total_specs = 0
    for ds_name in datasets:
        data_dir = VAL_DIR / ds_name
        if not data_dir.exists():
            print(f"[{model_key}] [跳过] 目录不存在：{data_dir}", flush=True)
            continue
        specs = build_specs(ds_name, data_dir, limit)
        for spec in specs:
            idx = global_idx
            global_idx += 1
            if idx % num_shards != shard:
                continue
            total_specs += 1

    global_idx = 0
    for ds_name in datasets:
        data_dir = VAL_DIR / ds_name
        if not data_dir.exists():
            continue
        specs = build_specs(ds_name, data_dir, limit)
        algo_dir = out_dir / ds_name / model_key
        algo_dir.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            idx = global_idx
            global_idx += 1
            if idx % num_shards != shard:
                continue
            sid = spec["sample"]
            out_path = algo_dir / f"{sid}.json"
            if out_path.exists() and not overwrite:
                total_done += 1
                continue

            try:
                t0 = time.perf_counter()
                img, gt_bboxes, source = load_sample(ds_name, data_dir, spec, dpi)
                ih, iw = img.shape[:2]
                detects = detector.detect(img, cfg["threshold"])
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception as exc:  # noqa: BLE001
                print(f"[{model_key}] 错误 {ds_name}/{sid}: {exc}", flush=True)
                continue

            detects_sorted = sorted(detects, key=lambda d: -d[1])
            det_bboxes = []
            detections = []
            for label, score, box in detects_sorted:
                cb = clamp_bbox(box, iw, ih)
                if cb is None:
                    continue
                det_bboxes.append(cb)
                detections.append({
                    "label": label,
                    "score": round(float(score), 4),
                    "bbox": cb,
                })

            iou_val = round(best_iou(det_bboxes, gt_bboxes), 4)
            rec = {
                "dataset": ds_name,
                "model": model_key,
                "model_title": title,
                "sample": sid,
                "source_file": source,
                "image_size": [iw, ih],
                "gt_bboxes": [list(b) for b in gt_bboxes],
                "det_bboxes": det_bboxes,
                "detections": detections,
                "best_iou": iou_val,
                "elapsed_ms": elapsed_ms,
            }
            out_path.write_text(
                json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

            total_done += 1
            if total_done % 20 == 0 or total_done == total_specs:
                print(f"[{model_key} shard {shard}] {total_done}/{total_specs}",
                      flush=True)

    print(f"[{model_key} shard {shard}] 完成，共处理 {total_done} 个样本", flush=True)


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def aggregate(out_dir, datasets, model_keys):
    summary = {"datasets": {}, "models": model_keys,
               "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for ds_name in datasets:
        summary["datasets"][ds_name] = {"models": {}}
        for key in model_keys:
            algo_dir = out_dir / ds_name / key
            ious, times, detected, errors = [], [], 0, 0
            files = sorted(algo_dir.glob("*.json")) if algo_dir.exists() else []
            for f in files:
                try:
                    rec = json.loads(f.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    errors += 1
                    continue
                ious.append(float(rec.get("best_iou", 0.0)))
                times.append(float(rec.get("elapsed_ms", 0.0)))
                if rec.get("det_bboxes"):
                    detected += 1
            summary["datasets"][ds_name]["models"][key] = {
                "title": MODELS[key]["title"],
                "total": len(ious),
                "detected": detected,
                "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
                "mean_ms": round(sum(times) / len(times), 2) if times else 0.0,
                "median_ms": round(float(statistics.median(times)), 2) if times else 0.0,
                "max_ms": round(max(times), 2) if times else 0.0,
                "errors": errors,
            }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def count_json(out_dir, ds_name, key):
    d = out_dir / ds_name / key
    if not d.exists():
        return 0
    return sum(1 for _ in d.glob("*.json"))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="并发评估 7 个开源印章模型")
    parser.add_argument("--datasets", type=str, default="all",
                        help="逗号分隔的数据集名，或 all")
    parser.add_argument("--models", nargs="*", choices=list(MODELS), default=None,
                        help="只跑指定模型，默认全部 7 个")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_7models",
                        help="结果输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="PDF 页面渲染分辨率")
    parser.add_argument("--limit", type=int, default=0,
                        help="每个数据集只处理前 N 个样本，0 表示全部")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的样本 JSON（默认跳过，支持断点续跑）")
    # 内部 worker 参数
    parser.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.datasets == "all":
        datasets = list(DATASETS)
    else:
        datasets = [d for d in args.datasets.split(",") if d]
        for d in datasets:
            if d not in DATASETS:
                raise SystemExit(f"未知数据集：{d}，可选：{DATASETS}")
    model_keys = args.models if args.models else list(MODELS.keys())

    if args.worker:
        run_worker(args.worker, args.shard, args.num_shards, datasets,
                   args.out_dir, args.dpi, args.limit, args.overwrite)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("/tmp/seal_7models_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"模型：{model_keys}")
    print(f"数据集：{datasets}")
    print(f"输出目录：{args.out_dir}")
    print("=" * 70, flush=True)

    # 统计每个数据集样本数（用于进度）
    ds_totals = {}
    total_samples = 0
    for ds_name in datasets:
        data_dir = VAL_DIR / ds_name
        if data_dir.exists():
            n = len(build_specs(ds_name, data_dir, args.limit))
            ds_totals[ds_name] = n
            total_samples += n

    # 每个模型启动 shards 个 worker 子进程
    procs = []
    for key in model_keys:
        cfg = MODELS[key]
        n_shards = max(1, int(cfg.get("shards", 1)))
        for shard in range(n_shards):
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", key,
                "--shard", str(shard),
                "--num-shards", str(n_shards),
                "--datasets", ",".join(datasets),
                "--out-dir", str(args.out_dir),
                "--dpi", str(args.dpi),
                "--limit", str(args.limit),
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            env = dict(os.environ)
            env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            env.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            # 控制每个进程的线程数，避免过多进程线程争抢
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("MKL_NUM_THREADS", "4")
            log_path = log_dir / f"{key}_{shard}.log"
            log_f = open(log_path, "w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
            procs.append({
                "key": key, "shard": shard, "n_shards": n_shards,
                "proc": p, "log": log_path, "logf": log_f,
            })

    print(f"已启动 {len(procs)} 个 worker 进程，日志目录：{log_dir}", flush=True)

    # 等待并输出进度
    t_start = time.perf_counter()
    next_report = 0.0
    while True:
        alive = [p for p in procs if p["proc"].poll() is None]
        elapsed = time.perf_counter() - t_start
        if elapsed >= next_report:
            parts = []
            for key in model_keys:
                got = sum(count_json(args.out_dir, ds, key) for ds in datasets)
                # 对多 shard 模型，总目标等于全部样本数；单 shard 也一样
                parts.append(f"{key}={got}/{total_samples}")
            print(f"[进度 {elapsed:6.1f}s 存活{len(alive)}] " + "  ".join(parts),
                  flush=True)
            next_report = elapsed + 30
        if not alive:
            break
        time.sleep(2)

    # 检查退出码
    failed = []
    for p in procs:
        rc = p["proc"].wait()
        p["logf"].close()
        if rc != 0:
            failed.append((p["key"], p["shard"], rc, str(p["log"])))

    print(f"\n全部 worker 结束，总耗时 {time.perf_counter() - t_start:.1f}s")
    if failed:
        for key, shard, rc, log in failed:
            print(f"[失败] {key} shard {shard} 退出码 {rc}，日志：{log}")

    summary = aggregate(args.out_dir, datasets, model_keys)
    print("\n==== 汇总（按数据集，mean_iou 降序） ====")
    for ds_name in datasets:
        print(f"\n--- {ds_name} ---")
        models_stat = summary["datasets"].get(ds_name, {}).get("models", {})
        for key, st in sorted(models_stat.items(), key=lambda kv: -kv[1]["mean_iou"]):
            print(f"{st['title']:26s} mean_iou={st['mean_iou']:.4f} "
                  f"detected={st['detected']}/{st['total']} "
                  f"mean_ms={st['mean_ms']:.1f} median_ms={st['median_ms']:.1f}")
    print(f"\n汇总已写入：{args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
