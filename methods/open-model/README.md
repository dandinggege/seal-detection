# 开源模型印章检测脚本说明

本目录实现 6 个脚本，分别调用 [open_models](../../open_models) 中下载的 6 个开源模型，
输入一张 PDF 页面截图，输出该页中**印章的位置**（JSON + 可选标注图）。

## 一、脚本一览

| 脚本 | 调用模型 | 本地权重 | 模型类别 | 印章判定方式 | 默认阈值 |
|------|----------|----------|----------|--------------|----------|
| [ooredoo_stamp_detection.py](ooredoo_stamp_detection.py) | Ooredoo Stamp Detection（YOLOS-small） | `open_models/ooredoo-stamp-detection` | 1 类 `stamp` | 输出全部检测框 | 0.5 |
| [bluecopa_rfdetr.py](bluecopa_rfdetr.py) | BlueCopa RF-DETR | `open_models/bluecopa-rf-detr-stamp-signature-detector` | 3 类（class_0/1/2） | `class_id == 1`（实测为印章） | 0.3 |
| [pp_doclayout_s.py](pp_doclayout_s.py) | PP-DocLayout-S（GFL） | `open_models/PP-DocLayout-S` | 23 类含 `seal` | `label == "seal"` | 0.5 |
| [pp_doclayout_m.py](pp_doclayout_m.py) | PP-DocLayout-M（GFL） | `open_models/PP-DocLayout-M` | 23 类含 `seal` | `label == "seal"` | 0.5 |
| [pp_doclayout_plus_l.py](pp_doclayout_plus_l.py) | PP-DocLayout_plus-L（DETR） | `open_models/PP-DocLayout_plus-L` | 20 类含 `seal` | `label == "seal"` | 0.5 |
| [pp_doclayout_v3.py](pp_doclayout_v3.py) | PP-DocLayoutV3 | `open_models/PP-DocLayoutV3` | 文档布局含 `seal` | `label == "seal"` | 0.5 |

`_common.py` 是公共工具：统一命令行参数、JSON 输出结构、标注图绘制、PaddleX 推理封装。

## 二、通用用法

```bash
cd methods/open-model

# 基本用法：终端打印 JSON
python3 pp_doclayout_s.py page.png

# 保存 JSON + 标注图（蓝框 + 类别 + 置信度）
python3 pp_doclayout_s.py page.png -o result.json --annotated page_det.png
```

通用参数：

| 参数 | 说明 |
|------|------|
| `image` | 必填，输入图片（PDF 页面截图）路径 |
| `-o, --out` | 输出 JSON 路径；不填则只打印到终端 |
| `--annotated` | 输出标注图路径 |
| `--threshold` | 置信度阈值，各脚本默认值见上表 |

从 PDF 生成页面截图示例：

```python
import fitz
doc = fitz.open("dataset/generated_pdfs/0.pdf")
doc[3].get_pixmap(dpi=150).save("page.png")   # 第 4 页
```

## 三、输出格式

```json
{
  "model": "PP-DocLayout-S",
  "image": "page.png",
  "image_size": [1241, 1754],
  "threshold": 0.5,
  "seal_count": 1,
  "seals": [
    {
      "label": "seal",
      "score": 0.9662,
      "bbox": [675.46, 1226.73, 1054.51, 1600.55],
      "center": [864.99, 1413.64]
    }
  ],
  "elapsed_ms": 2487.0,
  "total_boxes": 20,
  "seal_label": "seal"
}
```

- `bbox`：`[x1, y1, x2, y2]`，原点在**左上角**，单位与输入图片像素一致
- `center`：检测框中心点
- `seal_count`：本页检测到的印章数量
- `total_boxes`：版面模型输出的全部版面框数量（仅 4 个 PP-DocLayout 脚本有）
- `detections` / `class_names` / `seal_class_id` / `inference_shape`：仅 BlueCopa 脚本有，
  便于按类别 id 自行筛选

## 四、实测结果（`generated_pdfs/0.pdf` 第 4 页，150 dpi，1241×1754）

该页印章真实位置约 `[676, 1224, 1053, 1601]`。

| 脚本 | seal_count | 置信度 | 检测框 | 说明 |
|------|-----------|--------|--------|------|
| ooredoo_stamp_detection.py | 1 | 0.993 | [672, 1240, 1050, 1529] | 底部略短，但中心准确 |
| bluecopa_rfdetr.py | 1 | 0.513 | [668, 1218, 1066, 1608] | 需 `--shape 1120`，默认值已设置 |
| pp_doclayout_s.py | 1 | 0.966 | [675, 1227, 1055, 1601] | 与真值几乎重合 |
| pp_doclayout_m.py | 1 | 0.927 | [676, 1221, 1053, 1599] | 与真值几乎重合 |
| pp_doclayout_plus_l.py | 1 | 0.964 | [675, 1226, 1055, 1603] | 与真值几乎重合 |
| pp_doclayout_v3.py | 1 | 0.934 | [673, 1231, 1052, 1602] | 与真值几乎重合 |

## 五、各脚本实现要点

### 1. ooredoo_stamp_detection.py

- `transformers` 的 `AutoImageProcessor` + `AutoModelForObjectDetection`，`local_files_only=True` 离线加载
- 模型只有 1 类 `stamp`，输出即印章框；`post_process_object_detection` 直接给像素坐标
- 最快（约 0.5 s，含加载），适合批量预标注

### 2. bluecopa_rfdetr.py

- 依赖 `pip install rfdetr`，用 `rfdetr.from_checkpoint(ckpt, num_classes=3)` 加载
- **两个注意点**（脚本注释中也写明）：
  1. 仓库 `config.json` 写的是 4 类，但 checkpoint 分类头实际 3 类（4 行 = 3 类 + 背景），
     按 `num_classes=3` 才能完整加载权重；实测 `class_id=1` 为印章，可用 `--seal-class-id` 改
  2. 模型训练分辨率 560，直接用整页截图会**完全漏检**，脚本默认把推理分辨率提到
     `--shape 1120`（需为 56 的整数倍），此时可稳定检出
- 额外参数：`--shape`、`--class-names`、`--seal-class-id`

### 3~6. pp_doclayout_*.py

- 用 PaddleX 的 `create_model(model_name=..., model_dir=...)` 加载本地 Paddle Inference 权重，
  不联网、不重复下载
- 输出为该页所有版面元素（正文、标题、表格、`seal` 等），脚本只保留 `label == "seal"` 的框
- `inference.pdiparams` + `inference.yml` 也可直接用 Paddle Inference 加载，无需 PaddleX

## 六、已知限制

1. **PP-DocLayout 的 `seal` 是版面类别之一**，模型主要面向版面分析，印章样本占比低；
   在当前合成 PDF 上召回正常，但对真实扫描件、遮挡印章的召回需自行验证。
2. **BlueCopa 对合成 PDF 的泛化最弱**：640/784 分辨率下常检不到，
   1120 分辨率下可检出但置信度偏低（0.5 左右），且其类别索引与仓库文档不一致，
   实际使用时建议先用 `--class-names` 校准类别并人工核对少量样本。
3. **阈值影响很大**：`--threshold` 调低会引入大量误检（尤其版面模型的 `text` 类被错判为 `seal` 的概率仍存在），
   建议在真实样本上先做一轮阈值扫描。
4. 所有脚本均按**单页截图**处理，输入多页 PDF 需先自行渲染成图片再逐页调用。
