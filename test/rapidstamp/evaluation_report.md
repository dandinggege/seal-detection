# RapidStamp 印章检测评估报告

> 开源项目 [RapidStamp](https://github.com/RapidAI/RapidStamp)，YOLOX-Nano 检测 + 极坐标展开 + CTC/PP-OCRv5 识别，
> CPU 推理，无 GPU 依赖。本次重新拉取源码与 ONNX 权重后，在 `validation-dataset/` 三个数据集上复测。

## 一、评估设置

| 项目 | 说明 |
|------|------|
| 数据集 | `validation-dataset/` 下 3 个数据集，共 **602** 张 |
| 模型 | `open-projects/RapidStamp/models`（seal_det.onnx + seal_rec.onnx + seal_rec_ppocr.onnx） |
| 阈值 | `score_thresh=0.25`（模型发布默认值） |
| 匹配方式 | 检测框与所有 GT 框两两算 IoU 取最大值（best-match） |
| 指标 | mean/median IoU、acc@0.6/0.8/0.9 准确率、检出数（detected/total）、GT 召回@0.5、检测精确率@0.5、耗时 |
| 耗时 | `time.perf_counter()` 仅统计模型推理，不含图片读取 |
| 解释器 | `/opt/miniconda3/bin/python`（Python 3.13，onnxruntime 1.32） |

复现：

```bash
cd test/rapidstamp
/opt/miniconda3/bin/python run_rapidstamp_eval.py
# 阈值消融
/opt/miniconda3/bin/python run_rapidstamp_eval.py --score-thresh 0.15 --out-dir results_thresh015
```

## 二、三数据集结果

| 数据集 | 样本数 | mean IoU | median IoU | acc@0.6 | acc@0.8 | acc@0.9 | 检出 | GT召回@0.5 | 精确率@0.5 | 均值耗时 |
|--------|-------:|---------:|-----------:|--------:|--------:|--------:|-----:|-----------:|-----------:|---------:|
| synthetic-stamped-documents | 100 | 0.6284 | 0.7556 | 74.0% | 41.0% | 8.0% | 85/100 | 65.3% | 92.0% | 80.5 ms |
| Kaggle-StaVer | 400 | 0.0624 | 0.0000 | 4.8% | 0.8% | 0.0% | 213/400 | 6.7% | 10.4% | 97.5 ms |
| ai-generated_pdfs | 102 | 0.7701 | 0.9058 | 86.3% | 72.5% | 52.0% | 91/102 | 86.3% | 87.5% | 159.2 ms |
| 三数据集宏平均 | 602 | **0.4870** | — | 55.0% | 38.1% | 20.0% | — | — | — | 112.4 ms |

## 三、耗时

| 数据集 | mean | min | max | total |
|--------|-----:|----:|----:|------:|
| synthetic | 80.5 ms | 12.4 ms | 307.4 ms | 8.0 s |
| Kaggle | 97.5 ms | 15.5 ms | 520.4 ms | 39.0 s |
| ai-generated | 159.2 ms | 12.7 ms | 440.1 ms | 16.2 s |

未检出样本（空列表）直接返回，耗时仅约 15 ms；检出样本需要几何展开 + 多候选识别，约 150–300 ms。

## 四、结论

1. **ai-generated_pdfs 上表现最好**：mean IoU 0.7701、acc@0.8 72.5%，且能输出 8 类印章类别与环文识别文字。
2. **synthetic-stamped-documents 可用**：mean IoU 0.6284、精确率 92.0%，漏检主要来自小尺寸字戳（320 输入下字高不足）。
3. **Kaggle 蓝色验真戳失效**：mean IoU 0.0624、acc@0.8 0.8%，与 Ooredoo（0.6702）形成明显互补。
4. **纯 CPU、模型约 45 MB**，适合整页找中文公章 + 识字；要覆盖蓝色/黑白验真戳仍需其它方案或补充训练数据。

## 五、文件索引

| 内容 | 路径 |
|------|------|
| 评估脚本 | `test/rapidstamp/run_rapidstamp_eval.py` |
| 汇总结果 | `test/rapidstamp/results/summary.json` |
| 逐样本明细 | `test/rapidstamp/results/<数据集>/rapidstamp/predictions.json` |
| 各数据集汇总 | `test/rapidstamp/results/<数据集>/rapidstamp/summary.json` |
