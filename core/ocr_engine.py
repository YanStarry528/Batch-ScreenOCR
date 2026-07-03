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


class DualZoneOCREngine:
    """双区 OCR 引擎：整图识别 → 三层噪音过滤 → 语言特征分流 → 锚点清理。

    三层过滤：
      1. 空间层 — 排除图像顶部/底部的 UI 固定区域
      2. 模式层 — 排除匹配 exclusion_patterns 的文本行
      3. 锚点层 — 利用锚点词清理连续截图的文字重叠残留

    文本分流：
      - 包含 CJK 字符的行 → text_cn（翻译端）
      - 不含 CJK 字符的行 → text_source（源语言端）
    """

    _RE_CJK = re.compile(
        r"[一-鿿㐀-䶿豈-﫿"
        r"぀-ゟ゠-ヿ"       # 日文假名
        r"가-힯]"           # 韩文
    )
    _RE_TIME = re.compile(r"^\d{2}:\d{2}$")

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

        # OCR 置信度阈值（可配置）
        self.min_confidence = self.ocr_cfg.get("min_confidence", 0.3)

        # 加载 UI 噪音过滤配置
        noise_cfg = config.get("ui_noise_filter", {})
        self._noise_enabled = noise_cfg.get("enabled", True)
        self._zones = noise_cfg.get("exclusion_zones", {})
        self._patterns = noise_cfg.get("exclusion_patterns", [])
        # 兼容旧配置 anchor_marker (字符串) 和新配置 anchor_markers (列表)
        anchors_raw = noise_cfg.get("anchor_markers", None)
        if anchors_raw is None:
            anchor_single = noise_cfg.get("anchor_marker", "")
            self._anchors = [anchor_single] if anchor_single else []
        else:
            self._anchors = anchors_raw

        # 加载 Panel 区域提取配置（preset 优先 → 手动 panels → None 回退 CJK 分流）
        extraction_cfg = config.get("extraction") or {}
        preset_name = extraction_cfg.get("preset", None)
        if preset_name and preset_name in self._PRESETS:
            self._panels = self._PRESETS[preset_name]
            print(f"[OCR] 使用预设布局: {preset_name}")
        else:
            self._panels = extraction_cfg.get("panels", None)
            if preset_name:
                print(f"[OCR] 未知预设 '{preset_name}'，已回退到 panels 配置或 CJK 分流模式。可用预设: {list(self._PRESETS.keys())}")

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

    # ──────────── 三层过滤逻辑 ────────────

    @staticmethod
    def _box_center(box, img_w: int, img_h: int) -> Tuple[float, float]:
        """计算 4 点文本框在图像中的相对中心坐标 (x_ratio, y_ratio)。"""
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        cx = sum(xs) / (4 * img_w)
        cy = sum(ys) / (4 * img_h)
        return cx, cy

    def _is_in_exclusion_zone(self, x_ratio: float, y_ratio: float) -> bool:
        """判断一个点是否落在配置的排除区域内。"""
        top = self._zones.get("top", 0.0)
        bottom = self._zones.get("bottom", 0.0)
        left = self._zones.get("left", 0.0)
        right = self._zones.get("right", 0.0)
        return (
            y_ratio < top
            or y_ratio > (1.0 - bottom)
            or x_ratio < left
            or x_ratio > (1.0 - right)
        )

    def _matches_exclusion(self, text: str) -> bool:
        """检查文本是否命中排除模式（正则匹配）。兼容普通字符串和正则表达式。"""
        for pat in self._patterns:
            try:
                if re.search(pat, text):
                    return True
            except re.error:
                # 兼容旧配置：如果不是合法正则，回退到子字符串包含匹配
                if pat in text:
                    return True
        return False

    def _is_isolated_close_button(self, text: str, x_ratio: float, y_ratio: float) -> bool:
        """识别孤立的关闭按钮字符（通常是右下角的 X 或 ×）。"""
        stripped = text.strip()
        if stripped in ("X", "×", "✕", "✖", "✗", "✘", "╳", "关闭", "Close", "CLOSE"):
            if y_ratio > 0.85 and x_ratio > 0.55:
                return True
        return False

    def _clean_bleed(self, text: str) -> str:
        """利用锚点词列表清理截图重叠残留。

        遍历所有锚点，找到文本中最后出现的那个锚点位置，
        将其及其之前的所有内容丢弃（即只保留最后一个锚点之后的内容）。
        """
        if not self._anchors:
            return text
        best_idx = -1
        best_len = 0
        for anchor in self._anchors:
            idx = text.rfind(anchor)  # 用 rfind 找最后一次出现，只保留最后锚点之后的内容
            if idx != -1:
                end = idx + len(anchor)
                if end > best_idx + best_len:
                    best_idx = idx
                    best_len = len(anchor)
        if best_idx == -1:
            return text
        rest = text[best_idx + best_len:].strip()
        # 去掉开头可能残留的逗号、句号等标点
        rest = re.sub(r"^[,，.。、;；:：!！?？\s]+", "", rest)
        return rest

    # ──────────── 跨图文本去重 ────────────

    @staticmethod
    def _dedupe_cross_image(current_text: str, prev_text: str) -> str:
        """去掉当前文本中与上一张图片重叠的前缀/后缀部分。

        使用 difflib 寻找最长公共子串：如果上一张文本的尾部内容
        出现在了当前文本的开头部分，说明是截图重叠残留，将其裁剪。
        """
        if not prev_text or not current_text:
            return current_text
        import difflib
        sm = difflib.SequenceMatcher(None, prev_text, current_text)
        match = sm.find_longest_match(0, len(prev_text), 0, len(current_text))
        # 如果重叠部分超过上一张文本的 50% 且在当前位置开头附近（b < 10），才清理
        if match.size > len(prev_text) * 0.5 and match.b < 10:
            return current_text[match.b + match.size:].strip()
        return current_text

    # ──────────── 主入口 ────────────

    def extract_dual_text(self, img_path: str, prev_source: str = "", prev_cjk: str = "") -> Tuple[str, str]:
        """
        对整张截图做 OCR，经过三层噪音过滤后按语言特征分流。

        Args:
            img_path: 图片文件路径。
            prev_source: 上一张图片的 text_source，用于跨图文本去重。
            prev_cjk: 上一张图片的 text_cn，用于跨图文本去重。

        返回 (text_source, text_cn)。
        OCR 失败或图片无法读取时返回 ("", "")。
        """
        try:
            img = cv2.imdecode(
                np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        except Exception as e:
            print(f" 读取图片失败: {img_path}, 错误: {e}")
            return "", ""

        if img is None:
            print(f" 图片解码为空，跳过: {img_path}")
            return "", ""

        img_h, img_w = img.shape[:2]

        try:
            result = self.ocr.ocr(img, cls=True)
        except Exception as e:
            print(f" OCR 运行阶段发生非致命错误: {e}")
            return "", ""

        if not result or not result[0]:
            return "", ""

        source_lines: List[str] = []
        cjk_lines: List[str] = []
        excluded_count = 0

        for line in result[0]:
            box = line[0]         # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            text = line[1][0].strip()
            confidence = line[1][1]

            # 置信度 / 空行过滤
            if confidence < self.min_confidence or not text:
                continue
            # 时间格式过滤
            if self._RE_TIME.match(text):
                continue

            # === 三层噪音过滤 ===
            if self._noise_enabled:
                x_ratio, y_ratio = self._box_center(box, img_w, img_h)

                # 第一层：空间排除区域
                if self._is_in_exclusion_zone(x_ratio, y_ratio):
                    excluded_count += 1
                    continue

                # 第一层（补充）：孤立的关闭按钮
                if self._is_isolated_close_button(text, x_ratio, y_ratio):
                    excluded_count += 1
                    continue

                # 第二层：模式匹配
                if self._matches_exclusion(text):
                    excluded_count += 1
                    continue

            # --- CJK 字符分流 ---
            if self._RE_CJK.search(text):
                cjk_lines.append(text)
            else:
                source_lines.append(text)

        text_source = " ".join(source_lines)
        text_cjk = " ".join(cjk_lines)

        # 第三层：锚点清理（截图重叠残留）
        if self._noise_enabled:
            text_cjk = self._clean_bleed(text_cjk)

        if excluded_count > 0:
            print(f"  已过滤 {excluded_count} 条 UI 噪音行")

        # 跨图文本去重：去掉与上一张图片重叠的内容
        text_source = self._dedupe_cross_image(text_source, prev_source)
        text_cjk = self._dedupe_cross_image(text_cjk, prev_cjk)

        return (
            DataProcessor.clean_text(text_source),
            DataProcessor.clean_text(text_cjk),
        )

    # ──────────── Panel 区域提取 ────────────

    def _ocr_region(self, img_region: np.ndarray) -> str:
        """对裁剪后的图像区域做 OCR，返回清理后的纯文本。

        应用模式过滤（Layer 2）和锚点清理（Layer 3），
        跳过空间过滤（Layer 1），因为区域已经通过裁剪精确指定。
        """
        if img_region.size == 0:
            return ""
        try:
            result = self.ocr.ocr(img_region, cls=True)
        except Exception as e:
            print(f"  区域 OCR 错误: {e}")
            return ""
        if not result or not result[0]:
            return ""

        kept_lines: List[str] = []
        excluded_count = 0
        for line in result[0]:
            text = line[1][0].strip()
            confidence = line[1][1]

            if confidence < self.min_confidence or not text:
                continue
            if self._RE_TIME.match(text):
                continue

            if self._noise_enabled:
                if self._matches_exclusion(text):
                    excluded_count += 1
                    continue

            kept_lines.append(text)

        text = " ".join(kept_lines)

        if self._noise_enabled:
            text = self._clean_bleed(text)

        if excluded_count > 0:
            print(f"  已过滤 {excluded_count} 条 UI 噪音行")
        return DataProcessor.clean_text(text)

    def extract_by_panels(self, img_path: str) -> List[Dict[str, str]]:
        """按 extraction.panels 配置，对每个 panel 的指定区域做 OCR 提取。

        每个 panel 定义了一个独立的提取单元（如一个说话人、一个翻译方向）。
        对每个 panel：
          - 裁剪 source_zone 区域 → OCR → text_source
          - 裁剪 translation_zone 区域 → OCR → text_cn
          - label 作为 speaker 标识（空字符串则不标注）

        特殊模式：当 panel 含有 mode="bubble" 时，触发气泡检测模式，
        委托给 BubbleDetector 进行白色圆角气泡识别与颜色分类提取。

        Returns:
            [{ "speaker": "", "text_source": "...", "text_cn": "..." }, ...]
            有多少个 panel/bubble 就返回多少个 dict。
        """
        # --- 气泡模式分支 ---
        if self._panels and len(self._panels) == 1 and self._panels[0].get("mode") == "bubble":
            return self._extract_by_bubbles(img_path)

        try:
            img = cv2.imdecode(
                np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        except Exception as e:
            print(f" 读取图片失败: {img_path}, 错误: {e}")
            return [{"speaker": p.get("label", ""), "text_source": "", "text_cn": ""} for p in self._panels]

        if img is None:
            print(f" 图片解码为空，跳过: {img_path}")
            return [{"speaker": p.get("label", ""), "text_source": "", "text_cn": ""} for p in self._panels]

        img_h, img_w = img.shape[:2]
        results: List[Dict[str, str]] = []

        for panel in self._panels:
            label = panel.get("label", "")
            src_zone = panel.get("source_zone", [])
            tgt_zone = panel.get("translation_zone", [])

            text_source = ""
            text_cn = ""

            # 提取原文区域
            if src_zone and len(src_zone) == 4:
                y1, x1, y2, x2 = self._get_crop_bound(img_h, img_w, src_zone)
                crop = img[y1:y2, x1:x2]
                text_source = self._ocr_region(crop)

            # 提取翻译区域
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

    # ──────────── 气泡检测提取 ────────────

    def _extract_by_bubbles(self, img_path: str) -> List[Dict[str, str]]:
        """使用气泡检测模式提取对话文本。

        委托给 BubbleDetector 进行白色圆角气泡识别 + 颜色分类，
        按气泡从上到下输出每组原文与译文。

        Returns:
            [{ "speaker": "绿色气泡(右)"|"蓝色气泡(左)", "text_source": "...", "text_cn": "..." }, ...]
        """
        from core.bubble_detector import BubbleDetector
        detector = BubbleDetector(self.config)
        return detector.extract_bubble_text(img_path, self)

    # ──────────── 语言检测 ────────────

    def detect_source_language(self, text_source: str) -> Tuple[str, str]:
        """检测源语言的语种。

        Returns:
            (lang_code, lang_name)，如 ("en", "英语")。
        """
        return DataProcessor.detect_language(text_source)

    # ──────────── 区域裁剪 OCR（备用）────────────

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

    def _run_ocr(self, img_crop: np.ndarray) -> str:
        if img_crop.size == 0:
            return ""
        try:
            result = self.ocr.ocr(img_crop, cls=True)
            if not result or not result[0]:
                return ""
            lines = [
                line[1][0] for line in result[0] if line[1][1] > 0.5
            ]
            return " ".join(lines)
        except Exception as e:
            print(f"OCR execution error: {e}")
            return ""
