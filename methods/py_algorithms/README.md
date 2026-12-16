# 印章提取算法（Python 传统算法）

基于 OpenCV / NumPy / scikit-image 的传统图像处理算法，从图像中提取印章区域。
不依赖深度学习模型，无需训练数据，可本地部署。

## 目录结构

```
python_algorithms/
├── common.py              # 公共工具：参数解析、结果保存、连通域筛选
├── postprocess.py         # 20 种算法分别配置的 mask 后处理
├── run_all.py             # 批量运行所有无需模板的算法
├── requirements.txt       # 依赖清单
├── hsv_red.py             # 1  HSV 红色阈值检测
├── hsv_blue.py            # 2  HSV 蓝色阈值检测
├── hsv_multi.py           # 3  HSV 多颜色检测
├── rgb_threshold.py       # 4  RGB 颜色阈值
├── lab_color.py           # 5  Lab 颜色空间检测
├── gray_threshold.py      # 6  灰度阈值检测
├── adaptive_threshold.py  # 7  自适应阈值
├── otsu.py                # 8  Otsu 阈值分割
├── connected_components.py# 9  Connected Components 连通域
├── contour_detection.py   # 10 Contour 轮廓检测
├── hough_circle.py        # 11 Hough Circle 圆形检测
├── hough_ellipse.py       # 12 Hough Ellipse 椭圆检测
├── hough_line.py          # 13 Hough Line 直线检测
├── polygon_approx.py      # 14 Polygon Approximation 多边形近似
├── morphological.py       # 15 Morphological 形态学处理
├── watershed.py           # 16 Watershed 分水岭分割
├── grabcut.py             # 17 GrabCut 图割分割
├── template_matching.py   # 18 Template Matching 模板匹配
├── orb.py                 # 19 ORB 特征匹配
└── sift.py                # 20 SIFT 特征匹配
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

每个算法文件实现统一接口 `detect(img) -> mask`：
- 输入 `img`：BGR 顺序的 ndarray
- 输出 `mask`：单通道 uint8 二值掩码，255 表示印章区域

```bash
cd python_algorithms

# 运行单个算法
python3 hsv_red.py ../dataset/seal-for-pdf/0.jpg

# 批量运行 17 种无需模板的算法
python3 run_all.py ../dataset/seal-for-pdf/0.jpg --out-dir results

# 匹配类算法需要额外指定模板图
python3 template_matching.py <图像> --template <模板图>
python3 orb.py <图像> --template <模板图>
python3 sift.py <图像> --template <模板图>
```

常用可选参数：

| 参数 | 说明 |
|------|------|
| `--out-dir DIR` | 输出目录（默认 `results/`） |
| `--min-area N` | 过滤面积小于 N 的连通域 |
| `--show` | 弹窗显示结果 |

## 后处理

`postprocess.py` 为 20 种算法分别配置了对应的 mask 后处理，单文件运行、
`run_all.py` 以及评估脚本 `--postprocess` 都会调用：

| 算法类型 | 算法 | 后处理策略 |
|----------|------|------------|
| 颜色阈值 | hsv_red / hsv_blue / hsv_multi / rgb_threshold / lab_color | 3×3 开运算去噪点、小核闭运算连接笔画、填孔、碎片近邻聚类 |
| 灰度阈值 | gray_threshold | 若已有近方形大连通域则直接填孔，否则闭运算 + 近邻聚类（合并印章字符） |
| 自适应/Otsu | adaptive_threshold / otsu | 开运算去毛刺 + 闭运算 + 填孔 |
| 连通域 | connected_components | 闭运算 + 近邻聚类 |
| 轮廓/形态学 | contour_detection / morphological | 开闭运算去毛刺 + 连接断裂 + 填孔 |
| 几何 | hough_circle / hough_ellipse / polygon_approx | 填孔、包含框去重 |
| 直线 | hough_line | 较大核聚类，把线段围成候选矩形 |
| 分割 | watershed / grabcut | watershed 仅填孔；grabcut 开闭运算 + 聚类 |
| 匹配 | template_matching / orb / sift | 填孔（单区域输出） |

后处理参数（核尺寸、面积占比阈值）按图像短边自适应计算。

## 输出文件

每个算法在输出目录对应子文件夹下生成：

- `*_mask.png`：二值掩码（白色为印章区域）
- `*_overlay.png`：原图上用绿色半透明高亮印章区域

## 算法分类与适用场景

| 分类 | 算法 | 适用场景 |
|------|------|----------|
| 颜色检测 | HSV 红/蓝/多色、RGB、Lab | 红色、蓝色等彩色印章 |
| 二值化 | Otsu、自适应阈值、灰度阈值 | 黑色、灰色、褪色印章 |
| 几何检测 | Hough Circle/Ellipse/Line、Polygon | 圆形、椭圆、方形印章 |
| 区域检测 | Connected Components、Contour | 获取候选印章区域 |
| 图像处理 | Morphological | 改善候选区域连续性 |
| 区域分割 | Watershed、GrabCut | 辅助定位复杂区域 |
| 特征匹配 | Template Matching、ORB、SIFT | 已知印章模板定位 |

## 使用建议

传统算法适合做**辅助检测与候选框生成**，不建议单独承担通用 PDF 印章检测任务。
文件类型、扫描质量、印章颜色与背景复杂度变化较大时，单纯依赖颜色/几何算法容易漏检。

更务实的方案：

1. 传统算法只做候选框生成（提高召回），由深度学习分类器过滤误检；
2. 直接使用深度学习检测（YOLO / RT-DETR 等），传统算法退化为数据标注时的预标注工具。

> 注：`watershed`、`grabcut`、`template_matching`、`orb`、`sift` 本质是分割/匹配工具，
> 并非通用检测器，用于"自动检测未知印章"效果有限。
