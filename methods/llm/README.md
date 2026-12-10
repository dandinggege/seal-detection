# SealDetectAgent：印章检测 Agent 说明

本目录实现了一个「VLM 语义定位 + 墨迹确定性精修」的印章检测 Agent，入口为 [seal_detect_agent.py](./seal_detect_agent.py)。

输入一张文档页面图片（PDF 页面截图），输出印章的外接矩形 `bbox`，并在原图上绘制蓝色检测框。

---

## 1. 设计结论（为什么这样分工）

印章检测实际上包含两个难度完全不同的子问题：

| 子问题 | 需要的能力 | 合适的方法 |
| --- | --- | --- |
| 页面上有没有印章？大概在哪？ | 语义理解、版面常识 | VLM（DeepSeek `deepseek-flash`） |
| 框是否精确贴合印章外缘？ | 像素级坐标估计 | 颜色/形态学等确定性算法 |

实测表明：VLM 判断「有印章、大概位置」非常可靠（29/29 检出），但它的**像素级坐标估计误差约 ±10~20px**。
如果让 VLM 在验证环节反复给坐标，它只会在自身误差范围内来回震荡，表现为「越验证越偏离」。

因此当前版本（v3）的分工是：

```text
VLM：只负责“有没有、大概在哪”（召回 + 粗定位）
墨迹掩码：负责“精确到哪里”（像素级收紧，确定性、不震荡）
VLM：只对精修结果做一次语义复核，分歧时以客观墨迹结果为准
```

## 2. 版本演进

### v1：纯 VLM 迭代

- 每轮让 VLM 从零重估绝对坐标，反馈只给「太紧/太松」的方向。
- 问题：模型每轮重估误差大、反馈无具体数值，框来回震荡。
- 实测 IoU 逐轮 0.668 → 0.835 → 0.821 → 0.684 → 0.553，越验证越差。

### v2：数值化微调 + 局部放大

- VLM 只输出四条边各需移动的像素数，由程序确定性调整；
- 验证改为在「候选框外扩 35%、放大到最长边 1024px」的局部图上进行；
- 加入阻尼、单次调整上限、收敛保护、容差接受、最优候选回退。
- 效果：IoU 提升到约 0.90，但仍在 VLM 的估计误差内小幅震荡（如 0.959 → 0.776 → 0.949），且需 6~8 次调用。

### v3：加入墨迹确定性精修（当前版本）

- 在 VLM 粗框附近用红/蓝墨迹掩码 + 连通域求出像素级外框，一步到位；
- VLM 验证仅作为复核，`accepted_by=ink` 时以墨迹结果为准；
- 附近没有彩色墨迹（如黑白扫描件）时，自动回退到 v2 的数值迭代流程。
- 效果：29 个 PDF 全部检出，调用次数降至 2 次，mean IoU 0.9314，median 0.974。

## 3. 整体流程

```text
输入页面图片
   │
   ├─ 第 1 步：整页 VLM 检测 _detect()
   │     DETECT_PROMPT → {"found", "bbox", "confidence", "reason"}
   │     found=false → 直接返回“未发现印章”
   │
   ├─ 第 2 步：墨迹确定性精修 _snap_to_ink()
   │     红/蓝 HSV 掩码 → 连通域 → 拼接笔画 → 像素级外框
   │     失败（无彩色墨迹）则保留 VLM 粗框，走回退分支
   │
   ├─ 第 3 步：局部放大验证 + 数值调整 _verify()
   │     裁剪外扩 35% → 放大（≤3 倍，最长边 1024）→ 画蓝框
   │     VERIFY_PROMPT → {"valid", "issues", "adjust", "suggestion"}
   │
   ├─ 第 4 步：数值微调 _apply_adjust()
   │     裁剪图偏移 ÷ scale → 单边上限 20% → ×0.7 阻尼 → 应用到 bbox
   │
   └─ 第 5 步：判定与终止
         valid=true 或四边偏差 ≤ 容差 → 通过
         有墨迹精修结果 → 直接采用（accepted_by=ink）
         否则按调整量继续，最多 MAX_ATTEMPTS=10 次
         收敛（调整量 < 2px）提前结束
         仍未通过 → 返回迭代中四边偏差最小的候选框
```

坐标约定：原点在图片左上角，`bbox = [x1, y1, x2, y2]` 为像素整数，`x2 > x1`，`y2 > y1`。

## 4. 各阶段详细逻辑

### 第 1 步：整页 VLM 检测（`_detect`）

- 提示词 `DETECT_PROMPT` 传入图片宽高，要求模型：
  - 有印章：返回 `bbox`，要求贴合印章最外侧边缘、包含全部笔画；
  - 无印章：`found=false`；
  - 坐标必须是给定像素尺寸下的整数坐标。
- 模型输出经 `extract_json()` 解析，容忍 ```json 代码块、前后说明文字等噪声。
- `_clamp_bbox()` 做合法性处理：
  - 坐标排序、裁剪到图片范围内；
  - 任一边小于 `MIN_BOX_SIZE=8` 视为非法，按「未发现」处理。
- 这一阶段只要召回和粗定位，允许框不精确（后续由墨迹精修兜底）。

### 第 2 步：墨迹确定性精修（`_snap_to_ink` / `_snap_once` / `_ink_mask`）

印章通常为红色或蓝色，在 HSV 空间与黑色正文、白色纸张区分度很高，因此用颜色掩码即可得到像素级边界。

1. **搜索窗口**：以 VLM 粗框为中心，向四周外扩 `INK_SEARCH_MARGIN=0.4`（即每条边各扩 40% 框尺寸）。
2. **墨迹掩码** `_ink_mask`：

   | 颜色 | H | S | V |
   | --- | --- | --- | --- |
   | 红（低色相段） | 0~12 | ≥70 | ≥50 |
   | 红（高色相段） | 160~180 | ≥70 | ≥50 |
   | 蓝 | 85~135 | ≥60 | ≥40 |

   再做 9×9 闭运算，把断裂的笔画连成整体。
3. **连通域筛选** `_snap_once`：
   - 面积小于 `max(30, 窗口面积×0.2%)` 的小噪点丢弃；
   - 优先选取与 VLM 粗框相交的连通域（印章可能由多个笔画块组成）；
   - 再向四周迭代扩张（最多 3 轮，`pad = 框长边×10%`），把紧邻的碎片（如印章下方编号）纳入；
   - 若没有连通域与粗框相交（粗框偏了），退化为取面积最大的连通域。
4. **被窗口裁断的处理** `_snap_to_ink`：
   - 若精修框贴到了搜索窗边界（且该边界不在图片边缘），说明粗框过小导致印章被裁断；
   - 自动把外扩比例放大到 0.8、1.2 倍重试，直到精修框不再贴边。
5. **客观校验**（避免抓到远处的红色表格、logo 等）：
   - 墨迹像素数 ≥ 窗口面积 × `INK_MIN_AREA_RATIO=1%`；
   - 精修框面积 ≤ VLM 粗框面积 × 4；
   - 不满足则判定精修失败，返回 `None`，走 v2 回退分支。

精修成功后，后续验证与输出都以精修框为准，不再回到 VLM 粗框。

### 第 3 步：局部放大验证（`_make_crop` + `_verify`）

- 在整页大图上让 VLM 判断几十像素的偏差不可靠，因此先裁剪再验证：
  - 以候选框为中心外扩 `CROP_MARGIN=0.35`；
  - 放大倍数 `scale = min(1024 / 最长边, 3.0)`，小印章也能获得足够分辨率；
  - 在裁剪图上用蓝色 `(255,0,0)` 画出当前候选框，作为 VLM 的视觉参照。
- `VERIFY_PROMPT` 要求模型输出：
  - `valid`：四边是否都基本贴合；
  - `issues`：不贴合时列出边和问题类型（`too_tight | too_loose | cut_off`）；
  - `adjust`：**四条边各需移动的像素数**（正数外扩、负数内收，单位是裁剪图像素）；
  - `suggestion`：文字说明（仅记录，不参与计算）。
- 提示词中同时告知当前容差 `tol`：`tol = max(TOLERANCE_MIN_PX=6, 长边×TOLERANCE_RATIO=2%)`，
  换算到裁剪图坐标后写入提示词，避免模型在 ±10px 级别反复挑刺。
- `_verify` 返回值中除原始字段外，还记录：
  - `adjust_crop_px`：模型给出的裁剪图偏移；
  - `adjust_image_px`：换算回原图的偏移（÷ scale）；
  - `max_abs_adjust_px`：四边偏移绝对值的最大值，用于容差判断与「最优候选」比较；
  - `tolerance_px`：原图坐标下的容差；
  - `next_bbox`：应用调整后的下一轮候选框。

### 第 4 步：数值微调（`_apply_adjust`）

VLM 给出的偏移不直接整体采用，而是经过三道保护：

1. **换算**：裁剪图偏移 ÷ `scale` 得到原图像素偏移；
2. **限幅**：单条边单次调整量不超过框尺寸的 `ADJUST_MAX_RATIO=20%`；
3. **阻尼**：调整量 × `ADJUST_DAMPING=0.7`，避免一步过冲。

应用方式：

```text
x1' = x1 - left      y1' = y1 - top
x2' = x2 + right     y2' = y2 + bottom
```

（正数=向外扩，负数=向内收。）

若四边调整量绝对值都小于 `CONVERGE_EPS=2px`，返回 `None` 表示已收敛，主循环提前结束，避免无效调用。

### 第 5 步：判定与终止（`run`）

每一轮验证后按以下优先级判定：

1. **VLM 通过**：`valid=true` → `accepted_by="vlm"`；
2. **容差通过**：四边最大偏差 ≤ `tolerance_px` → `accepted_by="tolerance"`；
3. **墨迹结果优先**：存在墨迹精修框但 VLM 不认可 → 直接采用精修框，
   `accepted_by="ink"`，理由记为「以客观墨迹结果为准」（VLM 的坐标判断精度不足，不作为否决依据）；
4. **回退分支（无墨迹）**：按 `_apply_adjust` 结果继续下一轮；
   - `next_bbox` 为空（已收敛）或与当前框相同 → 提前结束；
5. **次数上限**：最多 `MAX_ATTEMPTS=10` 次 VLM 调用（第 1 次为整页检测）。

循环中始终维护 `best = (框, 四边最大偏差)`。若最终仍未通过，返回偏差最小的候选框，
`verified=false`，并在 `reason` 中说明，而不是直接丢弃结果。

## 5. 常量配置

| 常量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口地址（环境变量 `SEAL_LLM_BASE_URL` 可覆盖） |
| `LLM_API_KEY` | 脚本内置 | API Key（环境变量 `SEAL_LLM_API_KEY` 可覆盖） |
| `LLM_MODEL` | `deepseek-flash` | 模型名（可换 `deepseek-v4-pro`） |
| `LLM_TIMEOUT` | 120 | 单次请求超时（秒） |
| `LLM_TEMPERATURE` | 0.0 | 尽量稳定输出 |
| `MAX_ATTEMPTS` | 10 | 检测-验证循环最大 VLM 调用次数 |
| `MIN_BOX_SIZE` | 8 | 小于该边长的框视为非法（像素） |
| `CROP_MARGIN` | 0.35 | 验证裁剪时的外扩比例 |
| `CROP_MAX_SIDE` | 1024 | 局部验证图放大目标边长 |
| `ADJUST_DAMPING` | 0.7 | 调整量阻尼系数 |
| `ADJUST_MAX_RATIO` | 0.2 | 单边单次最大调整量（相对框尺寸） |
| `CONVERGE_EPS` | 2 | 调整量小于该值视为收敛（像素） |
| `TOLERANCE_RATIO` | 0.02 | 容差 = 长边 × 该比例 |
| `TOLERANCE_MIN_PX` | 6 | 容差下限（像素） |
| `INK_SEARCH_MARGIN` | 0.4 | 墨迹搜索窗外扩比例（贴边时自动放大重试） |
| `INK_MIN_AREA_RATIO` | 0.01 | 墨迹像素占搜索窗的最小比例 |

## 6. 输出结构

`run()` 返回一个字典（CLI 模式下会写成 JSON）：

```json
{
  "found": true,
  "verified": true,
  "image": "page.png",
  "image_size": [1241, 1754],
  "attempts": 2,
  "bbox": [678, 1227, 1051, 1600],
  "size": {"width": 373, "height": 373},
  "normalized_bbox": {"cx": 0.696, "cy": 0.806, "w": 0.300, "h": 0.213},
  "confidence": 0.98,
  "verification": {
    "valid": true,
    "issues": [],
    "adjust_crop_px": {"top": 0, "bottom": 0, "left": 0, "right": 0},
    "adjust_image_px": {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0},
    "max_abs_adjust_px": 0.0,
    "tolerance_px": 7.5,
    "next_bbox": null,
    "accepted_by": "vlm",
    "ink": {"ink_pixels": 12034, "bbox_before": [..], "window": [..], "margin": 0.4}
  },
  "annotated_image": "page_seal_detected.png",
  "reason": "VLM 验证通过",
  "history": [ ... ]
}
```

关键字段：

- `found`：是否检出印章；
- `verified`：结果是否通过验证（VLM / 容差 / 墨迹任意一种）；
- `bbox`：原图坐标下的最终框；
- `normalized_bbox`：归一化中心点与宽高（0~1，便于跨分辨率使用）；
- `verification.accepted_by`：`vlm | tolerance | ink`，表示通过依据；
- `history`：完整过程记录，元素为 `detect` / `ink_refine` / `verify` 三类节点，
  含每轮框、偏移、容差等，便于排查「为什么停在这一框」。

## 7. 调用方式

命令行：

```bash
python3 seal_detect_agent.py page.png -o result.json
python3 seal_detect_agent.py page.png --max-attempts 5 --save-attempts attempts/
```

- `--max-attempts`：最大 VLM 调用次数；
- `--save-attempts`：保存每轮验证使用的局部放大图（默认用完即删）。

Python 调用：

```python
from seal_detect_agent import SealDetectAgent

agent = SealDetectAgent("page.png", max_attempts=10)
result = agent.run()
print(result["found"], result["bbox"], result["verification"]["accepted_by"])
```

## 8. 实测结果

数据集：`dataset/generated_pdfs` 下 29 个 PDF（每个 PDF 一枚印章，150 dpi 渲染，约 1241×1754）。
评估脚本：`test/test_llm_agent.py`，IoU 与 `dataset` 中 GT（贴图旋转后的轴对齐外框）对比。

| 指标 | v2（VLM 迭代） | v3（当前版本） |
| --- | --- | --- |
| 检出 | 29/29 | 29/29 |
| VLM 调用次数 | 6~8 | 2 |
| mean IoU | 约 0.90 | 0.9314 |
| median IoU | — | 0.974 |
| IoU ≥ 0.95 | — | 25/29 |
| 通过依据 | vlm | vlm 20 / ink 8 / tolerance 1 |

说明：4 个 IoU 偏低的样本（0.50~0.77）并非检测偏移，而是 GT 定义问题——
对应的印章 PNG 自带大片白边，GT 记录的是贴图外框，贴墨迹的框 IoU 上限本身就只有 0.5~0.8。
例如 `stampDS-00364` 贴图 160×172，实际笔画只占 116×118，墨迹框 IoU 上限约 0.497，与实测 0.504 一致。

可重复性：对 29 个 PDF 连续跑两遍全量，最终 `bbox` 与 IoU **完全一致（29/29）**。
由于墨迹精修是确定性计算，VLM 只影响粗框与 `accepted_by` 的分布（两次分别为 vlm 20/ink 8/tolerance 1 与 vlm 12/ink 17），不影响最终框。

## 9. 已知局限

1. **单印章**：当前 Agent 每张图只返回一个印章框；页面有多枚印章时只保留与 VLM 粗框对应的那一枚。
2. **彩色印章优先**：墨迹精修依赖红/蓝掩码；黑白扫描件、绿色或其他颜色印章会走 v2 数值迭代回退，精度约 0.90 且需要更多次调用。
3. **网络依赖**：每次运行至少 2 次 VLM 调用，网络异常会直接抛错（无自动重试）。
4. **GT 白边问题**：评估口径中 GT 为贴图外框，含印章图片自带白边，贴墨迹的框会被系统性扣分。
