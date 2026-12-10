# 开源模型印章检测评估报告

## 一、评估设置

| 项目 | 说明 |
|------|------|
| 数据集 | `dataset/generated_pdfs` 共 **29** 个 PDF（合成文本 + 粘贴真实印章），每个 PDF 配同名 JSON 标注 |
| 输入 | 按 JSON 中的 `seal.page` 把印章所在页渲染成图片，**150 dpi**（约 1241×1754） |
| 真值 GT | JSON 中的 `seal.bbox_norm`（归一化、Y 轴自上而下）换算为像素框 |
| 匹配方式 | 取该模型置信度最高的印章框与 GT 计算 IoU（每页仅 1 枚印章） |
| 评价指标 | mean IoU、median IoU、**IoU≥0.8 视为识别成功**的准确率、检出数 |
| 模型 | `open_models/` 下 6 个 Apache-2.0 模型，权重全部本地加载 |
| 运行方式 | 每个模型独立子进程，模型只加载一次，逐 PDF 推理 |

复现命令：

```bash
cd test/open-models
python3 run_openmodel_eval.py                          # 全部 6 个模型
python3 run_openmodel_eval.py --models pp_doclayout_m   # 指定模型
python3 run_openmodel_eval.py --limit 3                 # 只跑前 3 个 PDF
```

## 二、总体排名

| 排名 | 模型 | mean IoU | median IoU | IoU≥0.8 准确率 | 检出 | 平均耗时 |
|------|------|----------|------------|----------------|------|----------|
| 1 | **PP-DocLayout-M** | **0.7908** | **0.968** | **79.3%** (23/29) | 24/29 | 375 ms |
| 2 | PP-DocLayoutV3 | 0.7396 | 0.945 | 75.9% (22/29) | 23/29 | 1043 ms |
| 3 | PP-DocLayout-S | 0.7159 | 0.945 | 65.5% (19/29) | 23/29 | **114 ms** |
| 4 | Ooredoo Stamp Detection | 0.6971 | 0.719 | 10.3% (3/29) | **29/29** | 224 ms |
| 5 | PP-DocLayout_plus-L | 0.5627 | 0.857 | 51.7% (15/29) | 18/29 | 727 ms |
| 6 | BlueCopa RF-DETR | 0.4822 | 0.867 | 51.7% (15/29) | 16/29 | 259 ms |

各模型阈值：Ooredoo 0.5、PP-DocLayout 系列 0.5、BlueCopa 0.3（推理分辨率 1120）。

## 三、检测质量分析

**关键发现：没有一个模型出现"检出了但框错"的情况，所有失败都是漏检。**

| 模型 | 无检测（漏检） | IoU<0.3（框错） | 说明 |
|------|----------------|-----------------|------|
| PP-DocLayout-M | 5 | 0 | 检出的 24 个中 23 个 IoU≥0.8，median 0.968 |
| PP-DocLayoutV3 | 6 | 0 | 精度接近 M，但速度慢 3 倍 |
| PP-DocLayout-S | 6 | 0 | 精度接近 M/V3，速度最快（114 ms） |
| Ooredoo | 0 | 0 | 全检出，但框偏紧导致 IoU 系统性偏低 |
| PP-DocLayout_plus-L | 11 | 0 | 检出的框质量很高（p90=0.996），但漏检最多 |
| BlueCopa | 13 | 0 | 只要检出就很准（median 0.867），漏检率近一半 |

因此本任务的瓶颈是**召回**，不是定位精度。

### 漏检明细

| 模型 | 漏检的 PDF |
|------|-----------|
| PP-DocLayout-M | stampDS-00117、stampDS-00130、stampDS-00364、stampDS-00366、stampDS-00399 |
| PP-DocLayout-S | 16、20、stampDS-00117、stampDS-00130、stampDS-00369、stampDS-00375 |
| PP-DocLayoutV3 | stampDS-00117、stampDS-00130、stampDS-00364、stampDS-00366、stampDS-00368、stampDS-00399 |
| PP-DocLayout_plus-L | 17、18、20、stampDS-00117、stampDS-00130、stampDS-00364、stampDS-00366、stampDS-00368、stampDS-00369、stampDS-00375、stampDS-00399 |
| BlueCopa | 10、12、13、15、16、17、18、19、20、stampDS-00117、stampDS-00130、stampDS-00364、stampDS-00375 |
| Ooredoo | 无 |

`stampDS-00117`、`stampDS-00130` 等文件是 5 个 PP-DocLayout 模型**共同漏检**的，说明这些页面（印章样式/颜色/叠加方式）对版面模型属于明显困难样本，可以优先拿去分析或补数据。

## 四、指标解读上的两个坑

1. **GT 框是旋转印章的轴对齐外接矩形**（印章带 -15°~+15° 随机旋转），外接矩形包含四个角的空白。
   模型输出越"紧贴印章"，IoU 反而越低。Ooredoo 正是这种情况：
   29/29 全检出、位置准确，但 mean IoU 只有 0.697、IoU≥0.8 仅 10.3%。**不能据此认为 Ooredoo 检得差。**
2. **mean IoU 会被漏检样本拉低**。如 BlueCopa 漏检 13 个（IoU=0），mean IoU 降到 0.48，
   但它对已检出样本的 median IoU 为 0.867。所以 mean IoU 与 IoU≥0.8 准确率要一起看。

## 五、结果文件

```
test/open-models/results/
├── summary.json              # 6 个模型的汇总指标
├── ooredoo/                  # 每个模型一个目录
│   ├── 0.json                # 检测框、得分、GT、IoU、全部候选框
│   ├── 0.png                 # 蓝框=检测，红框=GT，左上角标注 IoU
│   └── ...
├── bluecopa/
├── pp_doclayout_s/
├── pp_doclayout_m/
├── pp_doclayout_plus_l/
└── pp_doclayout_v3/
```

单条 JSON 示例（`pp_doclayout_m/0.json`）：

```json
{
  "pdf": "0.pdf",
  "page": 4,
  "image_size": [1241, 1754],
  "det_bbox": [676, 1221, 1053, 1599],
  "det_score": 0.9268,
  "gt_bbox": [676, 1224, 1053, 1601],
  "iou": 0.9962,
  "elapsed_ms": 402.3,
  "all_detections": [...]
}
```

## 六、结论与选型建议

1. **要精度：选 PP-DocLayout-M**（mean IoU 0.79、IoU≥0.8 达 79.3%），检出的框几乎与真值重合。
2. **要速度：选 PP-DocLayout-S**，114 ms/页，准确率只比 M 低约 14 个百分点，适合大批量预处理。
3. **要召回、能接受后处理：选 Ooredoo**，唯一 29/29 全检出的模型，框偏紧的问题可以通过对框做
   适度外扩（或按得分阈值放宽）弥补；它的单类 `stamp` 输出也最省事。
4. **不推荐 BlueCopa / PP-DocLayout_plus-L** 做当前数据的通用检测：漏检率分别 45% 和 38%，
   且 BlueCopa 还需把推理分辨率从 560 提到 1120 才可用。
5. 当前所有模型的短板都在**召回**。若要继续提升，优先做三件事：
   - 对漏检样本（尤其 5 个模型共同漏检的那几个）单独分析，补充训练/微调数据
   - 多模型结果融合：PP-DocLayout-M 保精度 + Ooredoo 保召回（并集后按 IoU 去重）
   - 阈值扫描：PP-DocLayout 系列统一用 0.5，压低阈值可换召回，需实测误检代价

## 七、与传统算法对比（同一数据集、同一指标）

| 方案 | mean IoU | IoU≥0.8 准确率 |
|------|----------|----------------|
| PP-DocLayout-M（开源模型） | 0.7908 | 79.3% |
| 传统算法：GrabCut | 0.8635 | 86.2% |
| 传统算法：Lab 颜色空间 | 0.9045 | 82.8% |

在**这组合成印章数据**上，传统颜色类算法的 IoU 反而高于开源模型——因为合成印章颜色纯、背景干净，
颜色阈值几乎完美契合；而通用模型是按真实扫描件训练的，存在域差异。
若数据换成真实扫描的银行单据（光照不均、印章与文字重叠、油墨褪色），预期结论会反转，
届时需要重新在本报告流程上跑一遍真实样本验证。
