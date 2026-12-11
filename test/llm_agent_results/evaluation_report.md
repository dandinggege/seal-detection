# LLM Agent 印章检测评估报告

> 用 VLM 印章检测 Agent（`methods/llm/seal_detect_agent.py`，DeepSeek 多模态）在三个验证数据集上做
> 检测评估，统计每图 IoU/正确率、每次请求耗时、总请求次数与平均每图请求次数。

## 一、评估设置

| 项目 | 说明 |
|------|------|
| 数据集 | `validation-dataset/` 下 3 个数据集，**每数据集抽样 30 张**（共 90 张） |
| 模型 | `SealDetectAgent`，底层 DeepSeek 多模态（`deepseek-flash`） |
| 检测流程 | 每图先 detect 一次，再进入 verify 自校验循环（每次 VLM 调用 = 1 次请求） |
| 匹配方式 | Agent 返回单个框，与所有 GT 框计算 best-match IoU |
| 正确率口径 | IoU≥0.8 记为正确 |
| 并发 | `ThreadPoolExecutor`，8 线程并发（请求为 I/O 密集） |
| 单图最大请求次数 | `max_attempts=10` |

复现命令：

```bash
cd test
python3 test_llm_agent.py --per-dataset 30 --workers 8   # 每数据集 30 张、8 并发
```

### 数据集说明

| 数据集 | 样本数 | 数据形态 | GT 来源 |
|--------|--------|----------|---------|
| synthetic-stamped-documents | 30 | 图片 + `metadata.jsonl` | `stamps[].bbox`（像素） |
| Kaggle-StaVer_Stamp-Verification_Dataset | 30 | 同名 png + json | `stamps[].bbox`（像素） |
| ai-generated_pdfs | 30 | 同名 pdf + json | 印章所在页渲染后，point 坐标转像素 |

## 二、总体结果

| 数据集 | 检出 found | mean IoU | IoU≥0.8 正确率 | 总请求次数 | 平均每图请求次数 |
|--------|-----------|----------|----------------|-----------|-----------------|
| synthetic-stamped-documents | 29/30 | 0.7121 | 56.7% (17/30) | 83 | 2.77 |
| Kaggle-StaVer_Stamp-Verification_Dataset | 21/30 | 0.4356 | 10.0% (3/30) | 59 | 1.97 |
| ai-generated_pdfs | 30/30 | **0.9744** | **100%** (30/30) | 60 | 2.00 |
| **合计/平均** | **80/90 (88.9%)** | **0.7074** | **55.6% (50/90)** | **202** | **2.24** |

## 三、每次请求耗时统计（重点）

单位 ms，越低越快。DeepSeek 云 API 延迟波动大（并发下偶发 30~65s 长尾）。

| 数据集 | 单次请求 mean | min | max | 平均每图总耗时 |
|--------|---------------|-----|-----|---------------|
| synthetic-stamped-documents | 13849.8 | 2024.1 | 65063.9 | 38391.0 |
| Kaggle-StaVer_Stamp-Verification_Dataset | 11359.6 | 2645.5 | 59793.7 | 22511.7 |
| ai-generated_pdfs | **6885.1** | 1986.7 | 37921.6 | 13826.8 |

结论：
- 单次请求延迟波动极大（2s ~ 65s），主要受 DeepSeek 服务端负载影响，与图片内容关系不大。
- ai-generated 每图总耗时最短（约 13.8s，因为平均每图仅 2.0 次请求、单次延迟也较低）。
- synthetic 每图总耗时最长（约 38.4s），因为它平均每图 2.77 次请求（自校验重试更多）。

## 四、请求次数统计（重点）

| 数据集 | 总请求次数 | 平均每图请求次数 | 说明 |
|--------|-----------|-----------------|------|
| synthetic-stamped-documents | 83 | 2.77 | 自校验重试最多 |
| Kaggle-StaVer_Stamp-Verification_Dataset | 59 | 1.97 | 检出失败的图只请求 1 次 |
| ai-generated_pdfs | 60 | 2.00 | 几乎全是「1 次 detect + 1 次 verify」即通过 |
| **合计** | **202** | **2.24** | — |

说明：Agent 每图至少 1 次请求（detect）；若 verify 不通过则追加请求，直到通过或达到 `max_attempts`。
因此「平均每图请求次数」越低说明自校验一次通过率越高。ai-generated 与 Kaggle 接近 2.0（一次过），
synthetic 达 2.77 说明部分样本第一版框与 GT 偏差较大、触发了额外校验。

## 五、各数据集表现分析

1. **ai-generated_pdfs（最佳，100% 正确率）**：AI 生成文档版式干净、印章颜色纯、无背景干扰，
   Agent 全部检出且 IoU 全部 ≥0.8（mean 0.9744），几乎与真值重合。
2. **synthetic-stamped-documents（中等，56.7%）**：检出率高（29/30），但 mean IoU 仅 0.7121，
   说明框偏松/偏紧或只检出多印章之一，定位精度不够稳。
3. **Kaggle-StaVer（最差，10.0%）**：真实扫描件油墨褪色、印章与文字重叠、光照不均，
   检出率仅 21/30，正确率 10%。这是当前 VLM Agent 的主要短板。

## 六、与传统/开源模型对比（同一数据集、IoU 口径）

| 方案 | synthetic | Kaggle | ai-generated |
|------|-----------|--------|--------------|
| LLM Agent（本次） | 0.7121 | 0.4356 | 0.9744 |
| 开源模型 Ooredoo | 0.6123 | 0.6702 | 0.7134 |
| 传统算法 Lab 颜色空间 | 0.7790 | 0.1875 | 0.9047 |

- 在 **ai-generated** 上，LLM Agent（0.9744）显著优于开源模型 Ooredoo（0.7134）与传统 Lab（0.9047）。
- 在 **Kaggle 真实扫描件** 上，LLM Agent（0.4356）优于传统 Lab（0.1875），但仍不如专门训练的 Ooredoo（0.6702）。
- LLM Agent 的优势在**语义理解**（能「看懂」印章），对干净文档近乎完美；劣势是**云端延迟大、成本高**。

## 七、结论与建议

1. **AI 生成/干净版式文档场景：LLM Agent 是当前最优**，mean IoU 0.97、正确率 100%。
2. **真实扫描件场景：仍首选开源专用模型 Ooredoo**（0.6702 > 0.4356），LLM Agent 漏检/错检明显。
3. **成本与延迟是 LLM Agent 的硬约束**：90 张图共 202 次请求，单次 2~65s；
   大规模批处理（如数万张）不适合直接调用云端 VLM，建议用开源模型做召回 + LLM 做难样本兜底。
4. 若要提升 Kaggle 表现，可考虑：对扫描件先做颜色/对比度增强再喂给 Agent、或换用更强 VLM。

## 八、结果文件

```
test/llm_agent_results/
├── summary.json                              # 3 个数据集的汇总指标（含耗时/请求次数）
├── synthetic-stamped-documents/
│   ├── stamp-0001.jpg/
│   │   ├── page.png                          # 输入图
│   │   ├── compare.png                       # 蓝框=检测，红框=GT，左上角 IoU
│   │   └── result.json                       # bbox/attempts/每次请求耗时/IoU
│   └── summary.json
├── Kaggle-StaVer_Stamp-Verification_Dataset/
└── ai-generated_pdfs/
```

单条 JSON 示例（`ai-generated_pdfs/0_1/result.json`）：

```json
{
  "dataset": "ai-generated_pdfs",
  "sample": "0_1",
  "image_size": [1241, 1754],
  "gt_bboxes": [[207, 589, 523, 905]],
  "det_bbox": [208, 590, 525, 905],
  "found": true,
  "attempts": 2,
  "best_iou": 0.9781,
  "correct": true,
  "request_times_ms": [2579.3, 18728.2],
  "total_elapsed_ms": 21307.5
}
```
