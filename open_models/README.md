# 开源印章检测模型清单

本目录存放从 Hugging Face 下载的 6 个开源文档印章 / 布局检测模型，全部为 **Apache-2.0** 许可，可本地离线部署与商用。

## 一、模型总表

| # | 模型 | Hugging Face 仓库 | 本地目录 | 权重文件 | 体积 | 检测类别 | 架构 |
|---|------|-------------------|----------|----------|------|----------|------|
| 1 | Ooredoo Stamp Detection | `Ooredoo-Group/ooredoo-stamp-detection` | [ooredoo-stamp-detection](ooredoo-stamp-detection) | `model.safetensors` | 116.9 MB | 1 类：`stamp` | YOLOS-small（ViT 编码器 + DETR 检测头） |
| 2 | BlueCopa RF-DETR | `bluecopa/rf-detr-stamp-signature-detector` | [bluecopa-rf-detr-stamp-signature-detector](bluecopa-rf-detr-stamp-signature-detector) | `checkpoint_best_ema.pth` | 351.7 MB | 4 类：`stamp` / `signature` / `checkbox_checked` / `checkbox_unchecked` | RF-DETR-base |
| 3 | PP-DocLayout-S | `PaddlePaddle/PP-DocLayout-S` | [PP-DocLayout-S](PP-DocLayout-S) | `inference.pdiparams` | 4.6 MB | 23 类，含 `seal` | PP-DocLayout（GFL） |
| 4 | PP-DocLayout-M | `PaddlePaddle/PP-DocLayout-M` | [PP-DocLayout-M](PP-DocLayout-M) | `inference.pdiparams` | 22.3 MB | 23 类，含 `seal` | PP-DocLayout（GFL） |
| 5 | PP-DocLayout_plus-L | `PaddlePaddle/PP-DocLayout_plus-L` | [PP-DocLayout_plus-L](PP-DocLayout_plus-L) | `inference.pdiparams` | 123.3 MB | 20 类，含 `seal` | PP-DocLayout（DETR） |
| 6 | PP-DocLayoutV3 | `PaddlePaddle/PP-DocLayoutV3` | [PP-DocLayoutV3](PP-DocLayoutV3) | `inference.pdiparams` | 124.8 MB | 文档布局，含 `seal` | PP-DocLayout 新一代 |

## 二、逐个说明

### 1. Ooredoo Stamp Detection

- 仓库：`Ooredoo-Group/ooredoo-stamp-detection`
- 权重：`model.safetensors`（116.9 MB），transformers 格式
- 基座：`hustvl/yolos-small`，`architectures = YolosForObjectDetection`
- 类别：仅 `stamp` 一类（`id2label = {"0": "stamp"}`）
- 输入尺寸：`512 × 864`（`image_size`），预处理后按最长边 960 / 最短边 640 缩放
- 训练信息（`metadata.json`）：350 张图 / 711 个标注，48 epoch，2025-10-19 发布
- 适用：**专门做文档印章定位**，单类、体积小、可离线，最贴近"PDF 印章检测"目标
- 加载方式：`transformers` 的 `AutoImageProcessor` + `AutoModelForObjectDetection`

```python
from transformers import AutoImageProcessor, AutoModelForObjectDetection
import torch
from PIL import Image

repo = "open_models/ooredoo-stamp-detection"
proc = AutoImageProcessor.from_pretrained(repo)
model = AutoModelForObjectDetection.from_pretrained(repo)

img = Image.open("page.png").convert("RGB")
inputs = proc(images=img, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
res = proc.post_process_object_detection(
    outputs, threshold=0.5, target_sizes=torch.tensor([img.size[::-1]]))[0]
# res["boxes"] / res["scores"] / res["labels"]
```

### 2. BlueCopa RF-DETR

- 仓库：`bluecopa/rf-detr-stamp-signature-detector`
- 权重：`checkpoint_best_ema.pth`（351.7 MB），PyTorch checkpoint
- 架构：`rf-detr-base`（Roboflow RF-DETR）
- 类别：4 类 `stamp` / `signature` / `checkbox_checked` / `checkbox_unchecked`
- 训练信息（`config.json`）：9139 张图 + 2587 张合成图，30 epoch，8×H100
- 官方指标（`config.json` 记录）：

| 类别 | mAP@50 | mAP@50:95 | Precision |
|------|--------|-----------|-----------|
| stamp | 0.908 | 0.571 | 0.945 |
| signature | 0.972 | 0.842 | 0.985 |
| checkbox_checked | 0.912 | 0.566 | 0.905 |
| checkbox_unchecked | 0.605 | 0.317 | 0.449 |
| 整体 | 0.849 | 0.574 | 0.821 |

- 加载方式：需要 `rfdetr` 包，按 `model_type=rf-detr-base`、`num_classes=4` 初始化模型后加载权重
- 适用：一份文档里**同时有印章、签名、勾选框**需要检测时；印章 mAP@50 达 0.908，是 6 个模型里专项精度最高的

### 3~6. PP-DocLayout 系列（PaddlePaddle）

- 仓库：`PaddlePaddle/PP-DocLayout-S` / `-M` / `_plus-L` / `PP-DocLayoutV3`
- 权重格式：Paddle Inference（`inference.pdiparams` + `inference.yml`），均附 `config.json`（V3 无）
- 定位：**文档布局检测**，从 23 类版面元素中识别印章（`seal`），不是专门的印章检测器
- 版本差异：

| 版本 | 权重 | 架构 | 类别数 | 特点 |
|------|------|------|--------|------|
| PP-DocLayout-S | 4.6 MB | GFL | 23 | 最快最轻，适合大批量粗筛 |
| PP-DocLayout-M | 22.3 MB | GFL | 23 | 速度与精度折中 |
| PP-DocLayout_plus-L | 123.3 MB | DETR | 20 | 精度较高，类别略有不同 |
| PP-DocLayoutV3 | 124.8 MB | PP-DocLayout V3 | 文档布局（含 `seal`） | 新一代布局检测 |

- PP-DocLayout-S / M / plus-L 的类别列表（`config.json` 中 `label_list`，其中 `seal` 即印章）：

```
paragraph_title, image, text, number, abstract, content, figure_title,
formula, table, table_title, reference, doc_title, footnote, header,
algorithm, footer, seal, chart_title, chart, formula_number,
header_image, footer_image, aside_text
```

> 注：`PP-DocLayout_plus-L` 为 DETR 架构，20 类，含 `seal`，无 `table_title` / `chart_title` / `header_image` / `footer_image`，另有 `reference_content`。

- 加载方式：PaddleX 的版面检测模块（`from paddlex import create_model; create_model("PP-DocLayout-S")`），
  或直接用 Paddle Inference 加载 `inference.pdiparams` + `inference.yml`

## 三、选型建议

| 需求 | 推荐模型 | 理由 |
|------|----------|------|
| 只做 PDF 印章检测 / 标注 | **Ooredoo Stamp Detection** | 单类 `stamp`，Transformers 原生支持，接入最简单 |
| 印章 + 签名 + 复选框 | **BlueCopa RF-DETR** | 三类联合检测，覆盖合同签署场景 |
| 需要版面上下文（表格、标题、正文） | PP-DocLayout-M / plus-L | 印章只是 23/20 类之一，可同时拿到版面结构 |
| 大批量、追求速度 | PP-DocLayout-S | 4.6 MB，推理最快 |
| 追求布局精度 | PP-DocLayout_plus-L / V3 | DETR 架构，精度更高 |

注意：PP-DocLayout 系列的 `seal` 类是为版面分析服务的，样本中印章占比低，
用于印章专项检测时召回率通常不如前两个专项模型。

## 四、下载与校验

- 下载命令（示例）：

```bash
hf download Ooredoo-Group/ooredoo-stamp-detection \
  --local-dir open_models/ooredoo-stamp-detection

hf download PaddlePaddle/PP-DocLayout_plus-L \
  --local-dir open_models/PP-DocLayout_plus-L
```

- 本机单连接下载被限速（约 130 KB/s），已改用多连接分块并发下载完成，各文件均已按 Hugging Face 返回的
  字节数校验一致。
- 每个目录下 `.cache/` 为下载缓存，可安全删除。
