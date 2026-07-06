"""
三层噪音过滤模块。

从 ocr_engine 中抽离，负责 OCR 识别结果的后处理清洗：
  1. 空间层 — 排除图像顶部/底部的 UI 固定区域
  2. 模式层 — 排除匹配 exclusion_patterns 的文本行
  3. 锚点层 — 利用锚点词清理连续截图的文字重叠残留
"""

import re
from typing import Dict, Any, Tuple


class NoiseFilter:
    """OCR 文本的三层噪音过滤器。

    每个 OCR 引擎实例持有一个 NoiseFilter，按顺序应用过滤规则。
    """

    _RE_TIME = re.compile(r"^\d{2}:\d{2}$")

    def __init__(self, config: Dict[str, Any]):
        noise_cfg = config.get("ui_noise_filter", {})
        self._enabled = noise_cfg.get("enabled", True)
        self._zones = noise_cfg.get("exclusion_zones", {})
        self._patterns = noise_cfg.get("exclusion_patterns", [])

        # 兼容旧配置 anchor_marker (字符串) 和新配置 anchor_markers (列表)
        anchors_raw = noise_cfg.get("anchor_markers", None)
        if anchors_raw is None:
            anchor_single = noise_cfg.get("anchor_marker", "")
            self._anchors = [anchor_single] if anchor_single else []
        else:
            self._anchors = anchors_raw

    # ──────────── 空间层 ────────────

    @staticmethod
    def box_center(box, img_w: int, img_h: int) -> Tuple[float, float]:
        """计算 4 点文本框在图像中的相对中心坐标 (x_ratio, y_ratio)。"""
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        cx = sum(xs) / (4 * img_w)
        cy = sum(ys) / (4 * img_h)
        return cx, cy

    @staticmethod
    def box_bounds(box) -> Tuple[float, float, float, float]:
        """计算文本框的边界范围 (x_min, x_max, y_min, y_max)，均为像素绝对值。"""
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        return min(xs), max(xs), min(ys), max(ys)

    def is_in_exclusion_zone(self, x_ratio: float, y_ratio: float) -> bool:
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

    def is_isolated_close_button(self, text: str, x_ratio: float, y_ratio: float) -> bool:
        """识别孤立的关闭按钮字符（通常是右下角的 X 或 ×）。"""
        stripped = text.strip()
        if stripped in ("X", "×", "✕", "✖", "✗", "✘", "╳", "关闭", "Close", "CLOSE"):
            if y_ratio > 0.85 and x_ratio > 0.55:
                return True
        return False

    # ──────────── 模式层 ────────────

    def matches_exclusion(self, text: str) -> bool:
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

    @staticmethod
    def is_time_format(text: str) -> bool:
        """判断是否为时间格式（如 01:23），这类文本通常不是翻译内容。"""
        return bool(NoiseFilter._RE_TIME.match(text.strip()))

    # ──────────── 锚点层 ────────────

    def clean_bleed(self, text: str) -> str:
        """利用锚点词列表清理截图重叠残留。

        遍历所有锚点，找到文本中最后出现的那个锚点位置，
        将其及其之前的所有内容丢弃（只保留最后一个锚点之后的内容）。
        """
        if not self._anchors:
            return text
        best_idx = -1
        best_len = 0
        for anchor in self._anchors:
            idx = text.rfind(anchor)
            if idx != -1:
                end = idx + len(anchor)
                if end > best_idx + best_len:
                    best_idx = idx
                    best_len = len(anchor)
        if best_idx == -1:
            return text
        rest = text[best_idx + best_len:].strip()
        rest = re.sub(r"^[,，.。、;；:：!！?？\s]+", "", rest)
        return rest

    # ──────────── 跨图文本去重 ────────────

    @staticmethod
    def dedupe_cross_image(current_text: str, prev_text: str) -> str:
        """去掉当前文本中与上一张图片重叠的前缀/后缀部分。

        使用 difflib 寻找最长公共子串：如果上一张文本的尾部内容
        出现在了当前文本的开头部分，说明是截图重叠残留，将其裁剪。
        """
        if not prev_text or not current_text:
            return current_text
        import difflib
        sm = difflib.SequenceMatcher(None, prev_text, current_text)
        match = sm.find_longest_match(0, len(prev_text), 0, len(current_text))
        if match.size > len(prev_text) * 0.5 and match.b < 10:
            return current_text[match.b + match.size:].strip()
        return current_text

    # ──────────── 组合过滤 ────────────

    def should_exclude(
        self,
        text: str,
        box,
        img_w: int,
        img_h: int,
        confidence: float,
        min_confidence: float,
    ) -> bool:
        """综合判断一条 OCR 文本行是否应该被过滤掉。

        按顺序检查：空文本 → 置信度 → 时间格式 → 空间层 → 关闭按钮 → 模式层。
        返回 True 表示该行应被丢弃。
        """
        if not text or not text.strip():
            return True
        if confidence < min_confidence:
            return True
        if self.is_time_format(text):
            return True

        if self._enabled:
            x_ratio, y_ratio = self.box_center(box, img_w, img_h)

            # 第一层：空间排除区域
            if self.is_in_exclusion_zone(x_ratio, y_ratio):
                return True

            # 第一层（补充）：孤立的关闭按钮
            if self.is_isolated_close_button(text, x_ratio, y_ratio):
                return True

            # 第二层：模式匹配
            if self.matches_exclusion(text):
                return True

        return False
