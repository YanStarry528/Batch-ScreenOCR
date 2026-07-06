# Batch-ScreenOCR: 批量截图 OCR 结构化提取工具

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-orange)](https://github.com/PaddlePaddle/PaddleOCR)

## 项目简介

一款本地化的翻译 App 截图批量 OCR 提取工具。自动将截图上的**源语言原文**与**翻译结果**分离为独立字段，支持多种截图布局（单翻译方向、左右对话面板等），输出结构化数据（Excel/CSV/JSON/Markdown/TXT），附带人工校对 UI。

### 核心特性

- **布局预设，零坐标配置** — 内置 5 种常见布局预设，选个名字即可，无需手工量像素
- **智能气泡切分** — Y 轴间距动态切分对话气泡 + 语种聚合分离原文/译文，替代传统 OpenCV 形态学检测
- **多翻译 App 噪声过滤** — 内置 Apple/Google/有道/DeepL/Papago/Timekettle 等 UI 关键词过滤，支持正则扩展
- **连续截图去重** — pHash 图像级去重 + 跨图文本级去重（自动裁剪重叠残影）
- **多格式导出** — Excel、CSV、JSON、Markdown、TXT 五种格式同时输出
- **人工校对 UI** — Tkinter 轻量界面，支持逐张校对修正

---

## 环境要求

- Python >= 3.11
- Windows / macOS / Linux

## 安装

```bash
# 克隆项目
git clone https://github.com/your-username/Batch-ScreenOCR.git
cd Batch-ScreenOCR

# 创建虚拟环境（推荐）
python -m venv .venv

# Windows 激活
.venv\Scripts\activate
# macOS/Linux 激活
source .venv/bin/activate

# 安装依赖
pip install -e .
```

> **注意**：`paddlepaddle==2.6.2` 是 CPU 版本，如需 GPU 加速请参考 [PaddlePaddle 官方文档](https://www.paddlepaddle.org.cn/)。

---

## 快速开始

### 1. 准备数据

将截图按如下目录结构放置（语种 → 环境 → 图片）：

```
data/input/
└── 英语/                  # 语种文件夹（名称映射见 config.yaml）
    ├── 安静/              # 环境文件夹
    │   └── 图片/          # 截图放这里
    │       ├── IMG_0001.PNG
    │       └── IMG_0002.PNG
    └── 噪音/
        └── 图片/
            ├── IMG_0010.PNG
            └── IMG_0011.PNG
```

> 也支持扁平结构（语种/图片），在 `config.yaml` 中设 `mode: "minimalist"` 即可。

### 2. 选择布局预设

打开 `config/config.yaml`，找到 `extraction` 段，选择匹配你翻译 App 的预设：

| 预设名 | 适用场景 |
|--------|---------|
| `top_source` | 原文在上半部分，翻译在下半部分（Apple/Google/有道翻译竖屏） |
| `bottom_source` | 翻译在上半部分，原文在下半部分 |
| `left_right_conversation` | 左右双面板对话模式，手动按区域裁剪左右半屏 |
| `left_right_conversation_bubble` | 左右对话模式，全图一次 OCR + Y 轴间距切分气泡 + 语种聚合（推荐 Timekettle 等） |
| `source_only` | 仅提取原文，无翻译区域（阅读/字幕截图） |
| `full_page` | 全图作为原文识别，不区分原文和翻译 |

```yaml
# config/config.yaml
extraction:
  preset: "top_source"   # ← 改这里
```

### 3. 运行

```bash
# 静默模式（批量处理，推荐）
python app.py --input "./data/input/英语" --config "./config/config.yaml" --no-ui

# 交互模式（带人工校对 UI）
python app.py --input "./data/input/英语" --config "./config/config.yaml"
```

### 4. 查看结果

输出在 `data/output/` 目录下：

```
data/output/
├── ocr_test_matrix.xlsx          # Excel 表格（推荐查看）
├── ocr_test_matrix.csv           # CSV
├── ocr_test_matrix.json          # JSON
├── ocr_test_matrix.md            # Markdown 表格
├── ocr_test_matrix_安静_source.txt   # 安静环境 - 原文
├── ocr_test_matrix_安静_cn.txt       # 安静环境 - 翻译
├── ocr_test_matrix_噪音_source.txt   # 噪音环境 - 原文
└── ocr_test_matrix_噪音_cn.txt       # 噪音环境 - 翻译
```

每条记录包含：语种、环境、图片路径、说话人（对话模式）、原文、翻译、是否重复。

---

## 运行命令

```bash
# 基本用法
python app.py --input <图片根目录> --config <配置文件路径>

# 参数说明
--input   必需，截图所在的根目录
--config  可选，默认 ./config/config.yaml
--no-ui   可选，静默模式跳过人工校对 UI，直接导出
```

### 示例

```bash
# Apple Translate 英语截图（预设 top_source）
python app.py --input "./data/input/英语" --no-ui

# Timekettle 中英对话截图（预设 left_right_conversation）
# 先在 config.yaml 中改为 preset: "left_right_conversation"，然后：
python app.py --input "./data/input/中英" --no-ui

# 带校对 UI 逐张检查
python app.py --input "./data/input/英语"
```

---

## 如何适配你的翻译 App

### 普通用户：选择预设

在 `config.yaml` 中改一行 `extraction.preset`，选一个最接近你截图布局的预设即可。

### 高级用户：自定义区域

如果预设不完全匹配，可以手动定义提取区域：

```yaml
extraction:
  # preset: "top_source"  # 注释掉 preset
  panels:
    - label: ""                          # label 为空 = 不区分说话人
      source_zone: [0.0, 0.0, 0.45, 1.0]       # 原文区域 [上边, 左边, 下边, 右边]，全图比例
      translation_zone: [0.55, 0.0, 0.95, 1.0]  # 翻译区域
```

多个 panel = 对话模式，每个 panel 生成一行：

```yaml
extraction:
  panels:
    - label: "说话人A"
      source_zone: [0.1, 0.0, 0.5, 0.48]
      translation_zone: [0.6, 0.0, 0.9, 0.48]
    - label: "说话人B"
      source_zone: [0.1, 0.52, 0.5, 1.0]
      translation_zone: [0.6, 0.52, 0.9, 1.0]
```

### 添加新翻译 App 的 UI 噪声过滤

在 `config.yaml` 的 `ui_noise_filter` 段添加：

```yaml
exclusion_patterns:
  - "你的翻译App关键词"         # 普通字符串
  - "关键词1|关键词2"           # 正则：匹配多个
  - "检测到.*语言"              # 正则：模式匹配

anchor_markers:
  - "你的锚点标记"              # 用于清理截图重叠残影
```

---

## 配置参考

### `config.yaml` 关键配置项

| 配置路径 | 说明 | 默认值 |
|---------|------|--------|
| `global.mode` | 目录扫描模式：`standard`(语种/环境/图片) / `minimalist`(扁平) | `standard` |
| `global.export_txt` | 是否导出 TXT 格式 | `true` |
| `image_processing.enable_deduplication` | 图片去重开关 | `true` |
| `image_processing.hash_threshold` | pHash 汉明距离阈值（越小越严格） | `4` |
| `ocr_config.lang` | PaddleOCR 语言模型 | `ch` |
| `ui_noise_filter.enabled` | UI 噪声过滤开关 | `true` |
| `ui_noise_filter.exclusion_patterns` | 排除文本模式（正则） | 见配置文件 |
| `ui_noise_filter.anchor_markers` | 截图重叠清理锚点列表 | 见配置文件 |
| `extraction.preset` | 布局预设名称 | `top_source` |
| `extraction.panels` | 手动提取区域（高级） | 未启用 |
| `language_mapping` | 文件夹名 → 显示名映射 | 60 种语言 |

---

## 项目结构

```
Batch-ScreenOCR/
├── app.py                  # 主入口
├── config/
│   └── config.yaml         # 所有运行时配置
├── core/
│   ├── scanner.py          # 目录扫描 & 元数据提取
│   ├── processor.py        # 图像去重 & 文本清洗 & 语言检测
│   ├── ocr_engine.py       # OCR 引擎（PaddleOCR + 三层噪声过滤 + Panel 提取）
│   ├── filter.py           # 三层噪音过滤模块（空间/模式/锚点）
│   ├── layout_analyzer.py  # 动态气泡切分 + 语种聚合（替代形态学检测）
│   ├── bubble_detector.py  # [已废弃] 旧版 OpenCV 气泡检测，不再调用
│   └── exporter.py         # 多格式导出（xlsx/csv/json/md/txt）
├── ui/
│   └── verifier.py         # Tkinter 人工校对 UI
├── data/
│   ├── input/              # 截图放这里
│   └── output/             # 结果输出这里
└── pyproject.toml
```

---

## License

MIT
