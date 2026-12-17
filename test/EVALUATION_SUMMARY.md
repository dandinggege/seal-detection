# test/ 印章检测与提取 评估总览

本文件汇总 `test/` 下四套评估在**同一批验证数据**上的结果，便于横向选型。
每个方案的完整报告、脚本与原始结果见各自目录。

- 更新日期：2026-12-16（RapidStamp / extractstamp 已重新拉取并复测）
- 数据：`validation-dataset/` 三个数据集，共 602 张
- 统一口径：检测框与所有 GT 框两两算 IoU 取最大值（best-match）；
  acc@x = 该样本 best IoU ≥ x 的占比

| 数据集 | 样本数 | 特点 |
|--------|-------:|------|
| synthetic-stamped-documents | 100 | 合成英文文本戳（APPROVED/PAID/COPY），红/蓝/绿/紫多色，±25° 旋转 |
| Kaggle-StaVer_Stamp-Verification_Dataset | 400 | 真实扫描件，GT 以**蓝色**小戳/签名条为主 |
| ai-generated_pdfs | 102 | AI 生成文档 + 粘贴真实印章，红蓝墨混合 |

## 一、汇总表

### 1.1 mean IoU

| 方案 | 类型 | synthetic | Kaggle | ai-generated | 宏平均 |
|------|------|----------:|-------:|-------------:|-------:|
| **RapidStamp**（YOLOX-Nano + 几何 + CTC） | 深度学习 | **0.6284** | 0.0624 | **0.7701** | **0.4870** |
| Ooredoo Stamp Detection | 深度学习 | 0.6123 | **0.6702** | 0.7134 | **0.6653** |
| PP-DocLayoutV3 | 版面模型 | 0.1708 | 0.0174 | 0.6086 | 0.2656 |
| BlueCopa RF-DETR | 深度学习 | 0.3134 | 0.0603 | 0.3347 | 0.2361 |
| PP-DocLayout-M | 版面模型 | 0.0711 | 0.0014 | 0.5803 | 0.2176 |
| PP-DocLayout-S | 版面模型 | 0.0823 | 0.0000 | 0.4937 | 0.1920 |
| PP-DocLayout_plus-L | 版面模型 | 0.0716 | 0.0163 | 0.4798 | 0.1892 |
| **PP-OCRv4_server_seal_det**（整页直喂） | 印章文字行检测 | 0.1246 | 0.0883 | 0.2611 | 0.1580 |
| **extractstamp**（红掩码 + Hough 圆） | 传统 CV（浏览器算法） | 0.0355 | 0.0000 | 0.3817 | 0.1391 |
| extractstamp（`bbox_scale=1.0`） | 传统 CV | 0.0258 | 0.0000 | 0.4382 | 0.1546 |
| py_algorithms 最优：SIFT 特征匹配 | 传统 CV（模板来自 GT，见备注） | 0.9828 | 0.8372 | 0.7494 | 0.8565 |
| py_algorithms 最优：Lab 颜色空间 | 传统 CV | 0.7790 | 0.1875 | **0.9047** | 0.6237 |

> `SIFT` / `template_matching` / `ORB` 在 synthetic 与 Kaggle 上的模板**取自该样本 GT 框裁剪**，
> 属于上界估计（相当于给了标准答案印章），只有 ai-generated 用的是独立印章原图。
> 因此这三行的前两列不可与其它方案直接横比。

### 1.2 acc@0.6 / 0.8 / 0.9

| 方案 | synthetic | Kaggle | ai-generated |
|------|-----------|--------|--------------|
| RapidStamp | 74.0 / 41.0 / 8.0% | 4.8 / 0.8 / 0.0% | 86.3 / 72.5 / 52.0% |
| RapidStamp（阈值 0.15） | 77.0 / 42.0 / 8.0% | 6.8 / 1.2 / 0.0% | 90.2 / 74.5 / 52.0% |
| Ooredoo | — / 11.0% / — | — / 53.5% / — | — / 20.6% / — |
| extractstamp | 4.0 / 3.0 / 2.0% | 0.0 / 0.0 / 0.0% | 48.0 / 21.6 / 2.0% |
| extractstamp（`bbox_scale=1.0`） | 3.0 / 0.0 / 0.0% | 0.0 / 0.0 / 0.0% | 48.0 / 43.1 / 23.5% |
| PP-OCRv4_server_seal_det | 3.0 / 1.0 / 0.0% | 1.2 / 0.2 / 0.0% | 15.7 / 3.9 / 0.0% |
| py_algorithms：Lab 颜色（ai-gen 最优） | 83.0 / 72.0 / 65.0% | 12.5 / 3.8 / 0.5% | 94.1 / 87.3 / 80.4% |

### 1.3 检出率与精确率

| 方案 | synthetic 检出 | Kaggle 检出 | ai-generated 检出 | ai-generated 精确率@0.5 |
|------|---------------:|------------:|------------------:|------------------------:|
| RapidStamp | 85/100 | 213/400 | 91/102 | 87.5% |
| Ooredoo | 99/100 | 380/400 | 101/102 | — |
| PP-OCRv4_server_seal_det | 100/100 | 400/400 | 102/102 | 3.5% |
| extractstamp | 6/100 | 2/400 | 53/102 | **94.3%** |
| py_algorithms：Lab 颜色 | 97/100 | 400/400 | 98/102 | — |

### 1.4 单图耗时

| 方案 | 环境 | synthetic | Kaggle | ai-generated |
|------|------|----------:|-------:|-------------:|
| RapidStamp | macOS arm64 CPU | 80 ms | 98 ms | 159 ms |
| extractstamp（含 HTTP 往返） | macOS arm64 CPU | 44 ms | 174 ms | 46 ms |
| extractstamp（仅服务端） | 同上 | 16 ms | 36 ms | 20 ms |
| PP-OCRv4_server_seal_det | 同上（Paddle CPU） | 10.5 s | 18.9 s | 10.6 s |
| PP-DocLayout-S / M / V3 | 同上 | 114 / 372 / 1030 ms | 146 / 403 / 1064 ms | 112 / 372 / 1023 ms |

## 二、各方案一句话结论

| 方案 | 结论 |
|------|------|
| **RapidStamp** | 中文公章整页场景最强（ai-gen mean IoU 0.77、acc@0.8 72.5%），跨域到蓝色验真戳失效；约 45 MB、无 GPU |
| **Ooredoo** | 跨域最均衡，Kaggle 蓝色戳唯一可用（acc@0.8 53.5%），但 ai-gen 上 acc@0.8 仅 20.6%、274 ms |
| **PP-DocLayout 系列** | 只对「干净版式文档」有效，真实扫描件全军覆没 |
| **extractstamp** | 只认**红色圆章**；精度极高（94.3%）但召回仅 49%；输出框自带 1.2 倍外扩，压低 IoU |
| **PP-OCRv4_server_seal_det** | 是**印章内文字行检测器**，不是实例检测器；整页直喂时会检正文，精确率仅 0.3–3.5%；官方 Hmean 98.21 是印章裁图上的文字行指标，与本表不可比；正确用法是放在定位器之后 |
| **py_algorithms** | 颜色类（Lab/自适应阈值/HSV 多色）在 ai-gen 上很强且极快，但 Kaggle 蓝色扫描件失效；匹配类高分依赖 GT 模板 |

## 三、关键归因（已量化）

### 3.1 颜色是三条分界线

对 ai-generated 的 GT 区域做 HSV 统计（extractstamp 的检出/漏检分组）：

| 分组 | n | 红色像素占比中位 | 蓝色中位 | 深色中位 |
|------|---:|-----------------:|---------:|---------:|
| extractstamp 检出 | 53 | **0.914** | 0.000 | 0.000 |
| extractstamp 漏检 | 49 | **0.002** | 0.072 | 0.033 |

- extractstamp 漏检中 32/49 红色像素 <2%、30/49 蓝色占比超过红色 → **被 HSV 红阈值直接滤掉**。
- Kaggle 数据集 98% 的 GT 是**蓝墨**，因此 extractstamp 与 RapidStamp 双双失效，
  只有 Ooredoo 保持可用。

### 3.2 输出框口径会显著改变 IoU

extractstamp 输出「半径 ×1.2 外扩的正方形」，理想 IoU 上限约 0.69。改为 1.0 后：

| ai-generated | mean IoU | acc@0.8 | acc@0.9 |
|---|---:|---:|---:|
| bbox_scale 1.2（原项目） | 0.3817 | 21.6% | 2.0% |
| bbox_scale 1.0 | 0.4382 | **43.1%** | **23.5%** |

→ 定位本身不差，差的是框的定义。评估不同工具时必须统一到「外接框」口径。

### 3.3 尺度影响小字戳

synthetic 的漏检主因是尺寸：RapidStamp 命中样本 GT 面积中位 3.61%、漏检样本仅 1.36%
（长边中位 218 px）。320 输入下字高不足。

## 四、选型建议

| 目标 | 推荐 | 理由 |
|------|------|------|
| 整页找中文公章 + 识字 | **RapidStamp** | ai-gen acc@0.8 72.5%、159 ms、45 MB、可 C++/移动端 |
| 覆盖蓝色/黑白验真戳 | **Ooredoo**（或补训练数据） | Kaggle acc@0.8 53.5%，其它方案接近 0 |
| 只抠红色圆章（造数据/去章） | **extractstamp** | 精确率 94.3%、服务端 20 ms；建议 `bbox_scale=1.0` |
| 追求 ai-gen 上极致精度、可接受无模型 | **py_algorithms Lab 颜色** | acc@0.8 87.3%、GPU 无关、实现简单 |
| 干净版式 PDF 文档 | PP-DocLayout-M | ai-gen acc@0.8 56.9%，比 V3 快近 3 倍 |

## 五、文件索引

| 目录 | 完整报告 | 脚本 | 结果 |
|------|----------|------|------|
| `test/rapidstamp/` | `evaluation_report.md` | `run_rapidstamp_eval.py` | `results/` |
| `test/extractstamp/` | `evaluation_report.md` | `extractstamp_service.py`、`run_extractstamp_eval.py` | `results/`、`results_scale1.0/` |
| `test/open-models/` | `evaluation_report.md`、`evaluation_report_ppocrv4_seal_det.md` | `run_openmodel_eval.py`、`run_ppocrv4_seal_eval.py` | `results/`、`results_ppocrv4_seal_det/` |
| `test/py_algorithms/` | `evaluation_report.md` | `run_evaluation.py` | `results/` |
| 开源项目源码 | — | — | `open-projects/RapidStamp/`、`open-projects/extractstamp/` |

各目录 `summary.json` 为机读汇总，`predictions.json` 为逐样本明细（GT、检测框、
最佳 IoU、耗时）。

## 六、复现

```bash
# RapidStamp
cd test/rapidstamp && /opt/miniconda3/bin/python run_rapidstamp_eval.py

# extractstamp（自动拉起 HTTP 服务）
cd test/extractstamp && /opt/miniconda3/bin/python run_extractstamp_eval.py
cd test/extractstamp && /opt/miniconda3/bin/python run_extractstamp_eval.py \
    --bbox-scale 1.0 --out-dir results_scale1.0

# PP-OCRv4_server_seal_det（自动拉起 N 个服务进程）
cd test/open-models && /opt/miniconda3/bin/python run_ppocrv4_seal_eval.py \
    --workers 2 --max-candidates 8

# 6 个开源模型
cd test/open-models && python3 run_openmodel_eval.py

# 20 个传统算法
cd test/py_algorithms && python3 run_evaluation.py
```

环境说明：RapidStamp 与 extractstamp 服务需要 `onnxruntime` / `opencv-python`，
本机用 `/opt/miniconda3/bin/python`（Python 3.13、ORT 1.32、OpenCV 4.13）验证通过；
PP-OCRv4 需 `paddlepaddle 3.3.0` + `paddlex 3.4.2`（同一环境已装）。
