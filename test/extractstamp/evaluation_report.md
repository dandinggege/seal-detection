# extractstamp 印章提取评估报告

> 开源项目 [extractstamp](https://github.com/xxss0903/extractstamp)，浏览器端 OpenCV.js 红色圆章提取工具。
> 本项目将其算法逐行移植为 Python HTTP 服务后，在 `validation-dataset/` 三个数据集上评估。

## 一、算法与服务

`extractstamp.js` 的处理链路：

1. HSV 红色阈值：H∈[0,10] 或 [170,179]，S≥50，V≥50
2. 掩码区域涂成纯红，转灰度 + 高斯模糊 (5×5, sigma=2)
3. `HoughCircles(dp=1, minDist=rows/6, param1=200, param2=50, minRadius=3%·min, maxRadius=50%·min)`
4. 按半径降序取前 6 个圆
5. 输出框为「半径 × 1.2 外扩的正方形」，并裁剪到图像范围

HTTP 服务：`test/extractstamp/extractstamp_service.py`

- `GET /health`
- `POST /extract?bbox_scale=1.2&top_k=6`，body 为图片原始字节
- 返回 `circles`、`boxes`、`red_pixels`、`server_ms`

移植一致性验证：仓库 `1.png` 的 4 个圆与浏览器端逐值一致
`[605.5, 879.5, 68.4] / [431.5, 880.5, 62.9] / [259.5, 879.5, 60.5] / [80.5, 877.5, 60.4]`。

## 二、评估设置

| 项目 | 说明 |
|------|------|
| 数据集 | `validation-dataset/` 下 3 个数据集，共 602 张 |
| 参数 | `bbox_scale=1.2`、`top_k=6`（与原项目一致） |
| 匹配方式 | 检测框与所有 GT 框两两算 IoU 取最大值（best-match） |
| 耗时 | 端到端 wall_ms（PNG 编码 + HTTP 往返）；服务端 server_ms |

复现：

```bash
cd test/extractstamp
/opt/miniconda3/bin/python run_extractstamp_eval.py
/opt/miniconda3/bin/python run_extractstamp_eval.py --bbox-scale 1.0 --out-dir results_scale1.0
```

## 三、三数据集结果（bbox_scale=1.2）

| 数据集 | 样本数 | mean IoU | acc@0.6 | acc@0.8 | acc@0.9 | 检出 | GT召回@0.5 | 精确率@0.5 | 端到端耗时 | 服务端耗时 |
|--------|-------:|---------:|--------:|--------:|--------:|-----:|-----------:|-----------:|-----------:|-----------:|
| synthetic | 100 | 0.0355 | 4.0% | 3.0% | 2.0% | 6/100 | 2.9% | 71.4% | 43.5 ms | 16.5 ms |
| Kaggle-StaVer | 400 | 0.0000 | 0.0% | 0.0% | 0.0% | 2/400 | 0.0% | 0.0% | 173.7 ms | 35.7 ms |
| ai-generated_pdfs | 102 | 0.3817 | 48.0% | 21.6% | 2.0% | 53/102 | 49.0% | **94.3%** | 45.6 ms | 20.2 ms |
| 宏平均 | 602 | 0.1391 | 17.3% | 8.2% | 1.3% | — | — | — | — | — |

## 四、bbox_scale 消融（ai-generated_pdfs）

| bbox_scale | mean IoU | acc@0.8 | acc@0.9 | 精确率@0.5 |
|------------|---------:|--------:|--------:|-----------:|
| 1.2（原项目） | 0.3817 | 21.6% | 2.0% | 94.3% |
| 1.0 | **0.4382** | **43.1%** | **23.5%** | 92.5% |

输出框自带 1.2 倍外扩，理想 IoU 上限约 0.69；改为 1.0 后定位精度恢复正常，说明定位本身不差，差的是框的口径。

## 五、结论

1. 只识别**红色圆形印章**：precision 94.3% 很高，但 ai-generated 召回仅 49%。
2. 漏检主因是颜色过滤（蓝色/非红印章被 HSV 阈值直接剔除）与形状（Hough 只找圆）。
3. Kaggle 数据集以蓝墨验真戳为主，几乎全漏；synthetic 以矩形文本戳为主，同样不适用。
4. 适合「红色圆章抠图 / 造数据 / 去章」场景；服务端单图约 16–36 ms，精确率高。

## 六、文件索引

| 内容 | 路径 |
|------|------|
| HTTP 服务 | `test/extractstamp/extractstamp_service.py` |
| 评估脚本 | `test/extractstamp/run_extractstamp_eval.py` |
| 主结果 | `test/extractstamp/results/` |
| 尺度消融 | `test/extractstamp/results_scale1.0/` |
