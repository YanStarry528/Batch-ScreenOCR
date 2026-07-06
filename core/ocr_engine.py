import os
# ============================================================
# 必须在 import paddleocr 之前设置环境变量
# 修复 PaddlePaddle 3.x 的 fused_conv2d + OneDNN 兼容性问题
# ============================================================
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["KMP_AFFINITY"] = "disabled"
os.environ["OMP_NUM_THREADS"] = "1"

import cv2
import numpy as np
import re
from typing import Dict, Any, Tuple, List

from paddleocr import PaddleOCR
from core.processor import DataProcessor
from core.filter import NoiseFilter
from core.layout_analyzer import LayoutAnalyzer


class DualZoneOCREngine:
    """双区 OCR 引擎：全图识别 → 噪音过滤 → 坐标聚类 / CJK 字符分流。

    两种工作模式：
      - 气泡模式（preset: left_right_conversation_bubble）：
        全图一次 OCR → NoiseFilter 三层过滤 → LayoutAnalyzer 坐标聚类
      - Panel 模式（其他 preset / 手动 panels）：
        按配置区域裁剪 → 分区 OCR → 标签归属
      - CJK 回退（无 preset 无 panels）：
        全图 OCR → CJK 字符检测分流原文/译文
    """

    # CJK 字符分流正则（仅用于回退模式）
    _RE_CJK = re.compile(
        r"[一-鿿㐀-䶿豈-﫿"
        r"぀-ゟ゠-ヿ"       # 日文假名
        r"가-힯]"           # 韩文
    )

    # 预设布局 → panels 配置映射，用户只需选 preset 名称，无需手动写坐标
    _PRESETS: Dict[str, List[Dict[str, Any]]] = {
        "top_source": [
            {"label": "", "source_zone": [0.0, 0.0, 0.45, 1.0], "translation_zone": [0.55, 0.0, 0.95, 1.0]},
        ],
        "bottom_source": [
            {"label": "", "source_zone": [0.55, 0.0, 0.95, 1.0], "translation_zone": [0.0, 0.0, 0.45, 1.0]},
        ],
        "left_right_conversation": [
            {"label": "左说话人", "source_zone": [0.55, 0.0, 0.92, 0.48], "translation_zone": [0.08, 0.0, 0.55, 0.48]},
            {"label": "右说话人", "source_zone": [0.55, 0.48, 0.92, 1.0], "translation_zone": [0.08, 0.48, 0.55, 1.0]},
        ],
        "left_right_conversation_bubble": [
            {"label": "", "mode": "bubble"},
        ],
        "source_only": [
            {"label": "", "source_zone": [0.05, 0.05, 0.95, 0.95], "translation_zone": []},
        ],
        "full_page": [
            {"label": "", "source_zone": [0.0, 0.0, 1.0, 1.0], "translation_zone": []},
        ],
    }

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ocr_cfg = config.get("ocr_config", {})
        self.min_confidence = self.ocr_cfg.get("min_confidence", 0.3)

        # 噪音过滤器（三层过滤）
        self.noise_filter = NoiseFilter(config)

        # 坐标聚类分析器（替代形态学气泡检测）
        self.layout_analyzer = LayoutAnalyzer(config)

        # 加载 Panel 区域提取配置（preset 优先 → 手动 panels → None 回退 CJK 分流）
        extraction_cfg = config.get("extraction") or {}
        preset_name = extraction_cfg.get("preset", None)
        if preset_name and preset_name in self._PRESETS:
            self._panels = self._PRESETS[preset_name]
            print(f"[OCR] 使用预设布局: {preset_name}")
        else:
            self._panels = extraction_cfg.get("panels", None)
            if preset_name:
                print(f"[OCR] 未知预设 '{preset_name}'，已回退到 panels 配置或 CJK 分流模式。"
                      f"可用预设: {list(self._PRESETS.keys())}")

        self._disable_mkldnn_via_api()

        ocr_kwargs = self._build_ocr_kwargs()
        print(f"[OCR] 初始化引擎 (lang={ocr_kwargs.get('lang')})...")
        self.ocr = PaddleOCR(**ocr_kwargs)
        print("[OCR] 引擎初始化成功。")

    # ──────────── 初始化辅助方法 ────────────

    def _disable_mkldnn_via_api(self):
        try:
            import paddle
            try:
                paddle.set_flags({"FLAGS_use_mkldnn": False})
            except Exception:
                pass
            try:
                if hasattr(paddle, "device"):
                    paddle.device.set_device("cpu")
            except Exception:
                pass
        except Exception:
            pass

    def _build_ocr_kwargs(self) -> Dict[str, Any]:
        lang = self.ocr_cfg.get("lang", "ch")
        use_angle_cls = self.ocr_cfg.get("use_angle_cls", True)
        use_onnx = self.ocr_cfg.get("use_onnx", False)
        kwargs = {
            "use_angle_cls": use_angle_cls,
            "lang": lang,
            "show_log": False,
            "enable_mkldnn": False,
        }
        if use_onnx:
            kwargs["use_onnx"] = True
        return kwargs

    # ──────────── 图片加载 ────────────

    @staticmethod
    def _load_image(img_path: str):
        """加载图片，返回 BGR 图像或 None。"""
        try:
            img = cv2.imdecode(
                np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        except Exception as e:
            print(f" 读取图片失败: {img_path}, 错误: {e}")
            return None
        if img is None:
            print(f" 图片解码为空，跳过: {img_path}")
        return img

    # ──────────── 全图 OCR ────────────

    def _ocr_full_image(self, img: np.ndarray) -> List[Tuple[List, str, float]]:
        """对整张图片执行 OCR，返回带坐标的文本块列表。

        Returns:
            [(box_4points, text, confidence), ...]
            识别失败返回空列表。
        """
        try:
            result = self.ocr.ocr(img, cls=True)
        except Exception as e:
            print(f" OCR 运行阶段发生非致命错误: {e}")
            return []

        if not result or not result[0]:
            return []

        blocks = []
        for line in result[0]:
            box = line[0]         # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            text = line[1][0].strip()
            confidence = line[1][1]
            blocks.append((box, text, confidence))

        return blocks

    # ──────────── CJK 字符分流回退模式 ────────────

    def extract_dual_text(self, img_path: str, prev_source: str = "", prev_cjk: str = "") -> Tuple[str, str]:
        """对整张截图做 OCR，经过三层噪音过滤后按语言特征分流。

        这是无 preset 配置时的回退模式：通过 CJK 字符检测分离原文与翻译。

        Args:
            img_path: 图片文件路径。
            prev_source: 上一张图片的 text_source，用于跨图文本去重。
            prev_cjk: 上一张图片的 text_cn，用于跨图文本去重。

        Returns:
            (text_source, text_cn)。OCR 失败时返回 ("", "")。
        """
        img = self._load_image(img_path)
        if img is None:
            return "", ""

        img_h, img_w = img.shape[:2]
        blocks = self._ocr_full_image(img)

        source_lines: List[str] = []
        cjk_lines: List[str] = []
        excluded_count = 0

        for box, text, confidence in blocks:
            # 综合过滤
            if self.noise_filter.should_exclude(text, box, img_w, img_h, confidence, self.min_confidence):
                excluded_count += 1
                continue

            # CJK 字符分流
            if self._RE_CJK.search(text):
                cjk_lines.append(text)
            else:
                source_lines.append(text)

        text_source = " ".join(source_lines)
        text_cjk = " ".join(cjk_lines)

        # 锚点清理 + 跨图去重
        if self.noise_filter._enabled:
            text_cjk = self.noise_filter.clean_bleed(text_cjk)

        if excluded_count > 0:
            print(f"  已过滤 {excluded_count} 条 UI 噪音行")

        text_source = self.noise_filter.dedupe_cross_image(text_source, prev_source)
        text_cjk = self.noise_filter.dedupe_cross_image(text_cjk, prev_cjk)

        return (
            DataProcessor.clean_text(text_source),
            DataProcessor.clean_text(text_cjk),
        )

    # ──────────── Panel 区域提取 ────────────

    def _ocr_region(self, img_region: np.ndarray) -> str:
        """对裁剪后的图像区域做 OCR，返回清理后的纯文本。

        应用模式过滤和锚点清理，跳过空间过滤（区域已通过裁剪精确指定）。
        """
        if img_region.size == 0:
            return ""
        blocks = self._ocr_full_image(img_region)

        kept_lines: List[str] = []
        excluded_count = 0
        rh, rw = img_region.shape[:2]

        for box, text, confidence in blocks:
            # 仅应用模式过滤（空间过滤对裁剪区域无意义）
            if not text or not text.strip():
                continue
            if confidence < self.min_confidence:
                continue
            if self.noise_filter.is_time_format(text):
                continue
            if self.noise_filter._enabled and self.noise_filter.matches_exclusion(text):
                excluded_count += 1
                continue
            kept_lines.append(text)

        text = " ".join(kept_lines)

        if self.noise_filter._enabled:
            text = self.noise_filter.clean_bleed(text)

        if excluded_count > 0:
            print(f"  已过滤 {excluded_count} 条 UI 噪音行")
        return DataProcessor.clean_text(text)

    def extract_by_panels(self, img_path: str) -> List[Dict[str, str]]:
        """按 extraction.panels 配置，对每个 panel 的指定区域做 OCR 提取。

        每个 panel 定义了一个独立的提取单元（如一个说话人、一个翻译方向）。

        特殊模式：当 panel 含有 mode="bubble" 时，触发坐标聚类模式，
        委托给 LayoutAnalyzer 进行几何空间关系的对话气泡解耦。

        Returns:
            [{ "speaker": "", "text_source": "...", "text_cn": "..." }, ...]
        """
        # --- 气泡模式分支：全图 OCR → 坐标聚类 ---
        if self._panels and len(self._panels) == 1 and self._panels[0].get("mode") == "bubble":
            return self._extract_by_layout_analysis(img_path)

        # --- 标准 Panel 模式：按区域裁剪 OCR ---
        img = self._load_image(img_path)
        if img is None:
            return [{"speaker": p.get("label", ""), "text_source": "", "text_cn": ""} for p in self._panels]

        img_h, img_w = img.shape[:2]
        results: List[Dict[str, str]] = []

        for panel in self._panels:
            label = panel.get("label", "")
            src_zone = panel.get("source_zone", [])
            tgt_zone = panel.get("translation_zone", [])

            text_source = ""
            text_cn = ""

            if src_zone and len(src_zone) == 4:
                y1, x1, y2, x2 = self._get_crop_bound(img_h, img_w, src_zone)
                crop = img[y1:y2, x1:x2]
                text_source = self._ocr_region(crop)

            if tgt_zone and len(tgt_zone) == 4:
                y1, x1, y2, x2 = self._get_crop_bound(img_h, img_w, tgt_zone)
                crop = img[y1:y2, x1:x2]
                text_cn = self._ocr_region(crop)

            results.append({
                "speaker": label,
                "text_source": text_source,
                "text_cn": text_cn,
            })

        return results

    # ──────────── 坐标聚类提取（替代气泡检测）────────────

    def _extract_by_layout_analysis(self, img_path: str) -> List[Dict[str, str]]:
        """全图一次 OCR → 噪音过滤 → 坐标聚类分析。

        这是 left_right_conversation_bubble 预设的核心实现：
          1. 整图送入 PaddleOCR，获取所有文本块及其绝对坐标
          2. NoiseFilter 过滤 UI 噪音
          3. LayoutAnalyzer 按几何空间关系聚类气泡并分离原文/译文

        Returns:
            [{speaker, text_source, text_cn}, ...] 按气泡从上到下排列。
        """
        img = self._load_image(img_path)
        if img is None:
            return []

        img_h, img_w = img.shape[:2]

        # 1. 全图一次 OCR
        all_blocks = self._ocr_full_image(img)

        # 2. 三层噪音过滤
        clean_blocks: List[Tuple[List, str, float]] = []
        excluded_count = 0
        for box, text, confidence in all_blocks:
            if self.noise_filter.should_exclude(text, box, img_w, img_h, confidence, self.min_confidence):
                excluded_count += 1
                continue
            clean_blocks.append((box, text, confidence))

        if excluded_count > 0:
            print(f"  已过滤 {excluded_count} 条 UI 噪音行")

        if not clean_blocks:
            print(f"  过滤后无有效文本，回退到 CJK 分流模式")
            src, cn = self.extract_dual_text(img_path)
            if src or cn:
                return [{"speaker": "", "text_source": src, "text_cn": cn}]
            return []

        # 3. 坐标聚类分析
        bubble_results = self.layout_analyzer.analyze(clean_blocks, img_w, img_h)

        if not bubble_results:
            print(f"  坐标聚类未发现气泡，回退到 CJK 分流模式")
            src, cn = self.extract_dual_text(img_path)
            if src or cn:
                return [{"speaker": "", "text_source": src, "text_cn": cn}]
            return []

        print(f"  坐标聚类发现 {len(bubble_results)} 个对话气泡")

        # 4. 锚点清理 + 文本清洗
        for r in bubble_results:
            if self.noise_filter._enabled:
                r["text_source"] = self.noise_filter.clean_bleed(r["text_source"])
                r["text_cn"] = self.noise_filter.clean_bleed(r["text_cn"])
            r["text_source"] = DataProcessor.clean_text(r["text_source"])
            r["text_cn"] = DataProcessor.clean_text(r["text_cn"])

        return bubble_results

    # ──────────── 语言检测 ────────────

    def detect_source_language(self, text_source: str) -> Tuple[str, str]:
        """检测源语言的语种。

        Returns:
            (lang_code, lang_name)，如 ("en", "英语")。
        """
        return DataProcessor.detect_language(text_source)

    # ──────────── 区域裁剪工具 ────────────

    def _get_crop_bound(
        self, img_h: int, img_w: int, zone: list
    ) -> Tuple[int, int, int, int]:
        mode = self.ocr_cfg.get("coordinate_mode", "ratio")
        if mode == "ratio":
            ymin, xmin, ymax, xmax = zone
            return (
                int(ymin * img_h), int(xmin * img_w),
                int(ymax * img_h), int(xmax * img_w),
            )
        else:
            return zone[0], zone[1], zone[2], zone[3]
