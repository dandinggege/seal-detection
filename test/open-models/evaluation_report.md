# 开源模型印章检测评估报告

> 在 `validation-dataset/` 下三个验证数据集上，用 6 个开源模型做印章检测，
> 与各数据集提供的真实位置（GT）计算 best-match IoU，并统计每张图片的处理耗时。

## 一、评估设置

| 项目 | 说明 |
|------|------|
| 数据集 | `validation-dataset/` 下的 3 个数据集（共 **602** 张图片） |
| 模型 | `open_models/` 下 6 个 Apache-2.0 模型，权重全部本地加载 |
| 匹配方式 | 检测框与所有 GT 框两两算 IoU，取最大值（best-match） |
| 评价指标 | mean IoU、IoU≥0.8 准确率、检出数（detected/total）、每图耗时 elapsed_ms |
| 耗时统计 | 每次模型调用用 `time.perf_counter()` 计时，汇总 mean/min/max/total |
| 运行方式 | 每个模型独立子进程，模型只加载一次，逐图推理 |

各模型阈值：Ooredoo 0.5、PP-DocLayout 系列 0.5、BlueCopa 0.3（推理分辨率 1120）。

复现命令：

```bash
cd test/open-models
python3 run_openmodel_eval.py                          # 全部 6 个模型 × 3 个数据集
python3 run_openmodel_eval.py --models pp_doclayout_m   # 指定模型
python3 run_openmodel_eval.py --limit 3                 # 每个数据集只跑前 3 个样本
```

### 数据集说明

| 数据集 | 样本数 | 数据形态 | GT 来源 |
|--------|--------|----------|---------|
| synthetic-stamped-documents | 100 | 图片 + `metadata.jsonl` | `stamps[].bbox`（像素） |
| Kaggle-StaVer_Stamp-Verification_Dataset | 400 | 同名 png + json | `stamps[].bbox`（像素） |
| ai-generated_pdfs | 102 | 同名 pdf + json | 印章所在页渲染后，point 坐标转像素 |

## 二、综合 Leaderboard（按三数据集平均 mean IoU 降序）

| 排名 | 模型 | 平均 IoU | 平均耗时 | synthetic | Kaggle | ai-generated |
|------|------|----------|----------|-----------|--------|--------------|
| 1 | **Ooredoo Stamp Detection** | **0.6653** | 274 ms | 0.6123 | 0.6702 | 0.7134 |
| 2 | PP-DocLayoutV3 | 0.2656 | 1039 ms | 0.1708 | 0.0174 | 0.6086 |
| 3 | BlueCopa RF-DETR | 0.2361 | 333 ms | 0.3134 | 0.0603 | 0.3347 |
| 4 | PP-DocLayout-M | 0.2176 | 382 ms | 0.0711 | 0.0014 | 0.5803 |
| 5 | PP-DocLayout-S | 0.1920 | 124 ms | 0.0823 | 0.0000 | 0.4937 |
| 6 | PP-DocLayout_plus-L | 0.1892 | 731 ms | 0.0716 | 0.0163 | 0.4798 |

## 三、每张图片处理时间（重点）

用户核心关注指标。单位 ms，越低越快。

| 模型 | synthetic<br>mean / min / max | Kaggle<br>mean / min / max | ai-generated<br>mean / min / max | 三数据集平均 |
|------|------|------|------|------|
| Ooredoo Stamp Detection | 247 / 199 / 455 | 341 / 306 / 392 | 232 / 207 / 302 | **274** |
| BlueCopa RF-DETR | 279 / 236 / 4040 | 326 / 277 / 620 | 395 / 353 / 474 | 333 |
| PP-DocLayout-S | **114 / 110 / 197** | **146 / 139 / 231** | **112 / 108 / 116** | **124** |
| PP-DocLayout-M | 372 / 366 / 461 | 403 / 392 / 488 | 372 / 365 / 378 | 382 |
| PP-DocLayout_plus-L | 723 / 706 / 1204 | 755 / 743 / 839 | 715 / 705 / 728 | 731 |
| PP-DocLayoutV3 | 1030 / 1014 / 1647 | 1064 / 1047 / 1101 | 1023 / 1010 / 1045 | 1039 |

结论：
- **PP-DocLayout-S 最快**（平均 124 ms/图，最稳定，min/max 波动仅约 100 ms 内）。
- **Ooredoo 次快**（274 ms）且精度最高，是速度与精度的最佳平衡点。
- **PP-DocLayoutV3 最慢**（1039 ms），约为 S 的 8 倍。
- BlueCopa 在 synthetic 上出现一次 **4040 ms** 的异常峰值（首次推理/显存抖动），其余稳定在 236–620 ms。

## 四、各数据集 Leaderboard

### 4.1 synthetic-stamped-documents（100 样本，合成红/蓝彩色文本戳）

| 排名 | 模型 | mean IoU | IoU≥0.8 | 检出 | 平均耗时 |
|------|------|----------|---------|------|----------|
| 1 | **Ooredoo** | **0.6123** | 11.0% (11) | 99/100 | 247 ms |
| 2 | BlueCopa | 0.3134 | 18.0% (18) | 68/100 | 279 ms |
| 3 | PP-DocLayoutV3 | 0.1708 | 12.0% (12) | 23/100 | 1030 ms |
| 4 | PP-DocLayout-S | 0.0823 | 4.0% (4) | 11/100 | 114 ms |
| 5 | PP-DocLayout_plus-L | 0.0716 | 5.0% (5) | 10/100 | 723 ms |
| 6 | PP-DocLayout-M | 0.0711 | 3.0% (3) | 10/100 | 372 ms |

### 4.2 Kaggle-StaVer_Stamp-Verification_Dataset（400 样本，真实扫描件红色公章）

| 排名 | 模型 | mean IoU | IoU≥0.8 | 检出 | 平均耗时 |
|------|------|----------|---------|------|----------|
| 1 | **Ooredoo** | **0.6702** | 53.5% (214) | 380/400 | 341 ms |
| 2 | BlueCopa | 0.0603 | 2.8% (11) | 43/400 | 326 ms |
| 3 | PP-DocLayoutV3 | 0.0174 | 1.0% (4) | 10/400 | 1064 ms |
| 4 | PP-DocLayout_plus-L | 0.0163 | 0.8% (3) | 9/400 | 755 ms |
| 5 | PP-DocLayout-M | 0.0014 | 0.0% (0) | 3/400 | 403 ms |
| 6 | PP-DocLayout-S | 0.0000 | 0.0% (0) | 1/400 | 146 ms |

> 真实扫描件上，**PP-DocLayout 系列几乎全部失效**（检出率 <2.5%），只有 Ooredoo 保持 95% 检出、53.5% IoU≥0.8。

### 4.3 ai-generated_pdfs（102 样本，AI 生成文档 + 粘贴真实印章）

| 排名 | 模型 | mean IoU | IoU≥0.8 | 检出 | 平均耗时 |
|------|------|----------|---------|------|----------|
| 1 | **Ooredoo** | **0.7134** | 20.6% (21) | 101/102 | 232 ms |
| 2 | PP-DocLayoutV3 | 0.6086 | 57.8% (59) | 69/102 | 1023 ms |
| 3 | PP-DocLayout-M | 0.5803 | 56.9% (58) | 64/102 | 372 ms |
| 4 | PP-DocLayout-S | 0.4937 | 49.0% (50) | 54/102 | 112 ms |
| 5 | PP-DocLayout_plus-L | 0.4798 | 42.2% (43) | 55/102 | 715 ms |
| 6 | BlueCopa | 0.3347 | 37.3% (38) | 38/102 | 395 ms |

> 在 AI 生成文档上，PP-DocLayout 系列的 IoU≥0.8 准确率（42%–58%）反超 Ooredoo（20.6%），
> 说明版面模型对"干净版式文档 + 印章"更敏感，但 Ooredoo 的 mean IoU 仍最高（检出最全）。

## 五、结论与选型建议

1. **综合最优：Ooredoo Stamp Detection**。三个数据集 mean IoU 全面领先（0.61–0.71），
   平均 274 ms/图，是唯一在真实扫描件上还能用的模型（380/400 检出）。
2. **要速度：PP-DocLayout-S**（124 ms/图），但只在 ai-generated 上可用，真实扫描件完全失效。
3. **版式文档场景：PP-DocLayout-M / V3** 在 ai-generated 上 IoU≥0.8 达 57%–58%，
   M 比 V3 快近 3 倍（372 vs 1023 ms），优先选 M。
4. **不推荐 BlueCopa / PP-DocLayout_plus-L**：BlueCopa 在真实扫描件上检出率仅 10.8%，
   plus-L 又慢（731 ms）又没比 S/M 更好。
5. **域差异明显**：PP-DocLayout 系列按"文档版面"训练，对真实扫描公章（Kaggle）几乎不适用；
   Ooredoo 是专门的印章检测模型，跨域泛化最好。若要覆盖真实单据场景，优先 Ooredoo。

## 六、结果文件

```
test/open-models/results/
├── summary.json                              # 6 模型 × 3 数据集汇总（含耗时）
├── synthetic-stamped-documents/
│   ├── ooredoo/
│   │   ├── stamp-0001.jpg.json               # 检测框、得分、GT、best_iou、elapsed_ms
│   │   ├── stamp-0001.jpg.png                # 蓝框=检测，红框=GT，左上角标注 IoU
│   │   └── summary.json
│   └── ...
├── Kaggle-StaVer_Stamp-Verification_Dataset/
└── ai-generated_pdfs/
```

单条 JSON 示例（`synthetic-stamped-documents/ooredoo/stamp-0001.jpg.json`）：

```json
{
  "dataset": "synthetic-stamped-documents",
  "sample": "stamp-0001.jpg",
  "model": "Ooredoo Stamp Detection",
  "image_size": [1240, 1754],
  "gt_bboxes": [[147, 1236, 426, 1366], [625, 1254, 875, 1389]],
  "det_bboxes": [[150, 1240, 421, 1362]],
  "det_scores": [0.9986],
  "best_iou": 0.9116,
  "elapsed_ms": 231.4,
  "all_detections": [...]
}
```
