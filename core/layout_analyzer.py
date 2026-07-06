"""
动态气泡切分 + 语种断点聚合引擎。

算法流程（参考 lizi.py 实现）：
  1. 全图文本块按 Y 轴排序，纵向间隙 > N 倍行高 → 切分气泡
  2. 每个气泡内按语种聚合：含中文的行 → 译文组，不含中文的行 → 原文组
  3. 气泡首行语种决定说话人身份：首行含中文 → 左说话人，首行不含中文 → 右说话人
"""

import re
from typing import Dict, Any, List, Tuple


class LayoutAnalyzer:
    """动态气泡切分 + 语种聚合分析器。"""

    # 正则：检测中文字符
    _RE_CHINESE = re.compile(r"[一-龥]")

    def __init__(self, config: Dict[str, Any]):
        layout_cfg = config.get("layout_analysis", {})
        # 同气泡纵向级联阈值（行高的倍数），默认 2.2
        self.vertical_gap_multiplier = layout_cfg.get("vertical_gap_multiplier", 2.2)
        # 调试开关
        self.debug_coordinates = layout_cfg.get("debug_coordinates", False)

    # ──────────── 语种判定 ────────────

    @classmethod
    def is_chinese(cls, text: str) -> bool:
        """判断文本行是否包含中文字符。"""
        return bool(cls._RE_CHINESE.search(text))

    # ──────────── 文本块构建 ────────────

    @staticmethod
    def _build_block(box, text: str) -> Dict[str, Any]:
        """从 OCR 输出的 4 点矩阵构建标准化文本块。"""
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        return {
            "text": text,
            "x_min": min(xs),
            "x_max": max(xs),
            "y_min": min(ys),
            "y_max": max(ys),
            "y_center": (min(ys) + max(ys)) / 2,
            "line_height": max(ys) - min(ys),
        }

    # ──────────── 气泡纵向切分 ────────────

    def split_into_bubbles(
        self,
        blocks: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        """按 Y 轴间距动态切分气泡。

        全图文本块按 Y 从上到下扫描。相邻两行的 Y 距 > 前一行高的 N 倍时，
        判定为气泡边界（换人发言或新发言）。
        """
        if not blocks:
            return []

        bubbles: List[List[Dict[str, Any]]] = []
        current_bubble = [blocks[0]]

        for i in range(1, len(blocks)):
            prev = blocks[i - 1]
            curr = blocks[i]
            y_gap = curr["y_center"] - prev["y_center"]
            threshold = prev["line_height"] * self.vertical_gap_multiplier

            if y_gap > threshold:
                bubbles.append(current_bubble)
                current_bubble = [curr]
            else:
                current_bubble.append(curr)

        bubbles.append(current_bubble)
        return bubbles

    # ──────────── 气泡内语种聚合 ────────────

    @classmethod
    def group_by_language(
        cls,
        bubble_blocks: List[Dict[str, Any]],
    ) -> Tuple[str, str]:
        """对单个气泡内的文本行按语种聚合。

        含中文的行全部合并为译文组，不含中文的行全部合并为原文组。
        """
        chinese_parts = []
        english_parts = []

        for row in bubble_blocks:
            if cls.is_chinese(row["text"]):
                chinese_parts.append(row["text"])
            else:
                english_parts.append(row["text"])

        return " ".join(english_parts), " ".join(chinese_parts)

    # ──────────── 主入口 ────────────

    def analyze(
        self,
        ocr_blocks: List[Tuple[List[List[int]], str, float]],
        img_w: int,
        img_h: int,
    ) -> List[Dict[str, str]]:
        """对全图 OCR 结果进行动态气泡切分与语种聚合分析。

        算法流程：
          1. 构建文本块，按 Y 轴排序
          2. 纵向间距切分气泡
          3. 逐气泡：首行语种定左右 → 语种聚合分离原文/译文

        Args:
            ocr_blocks: OCR 原始结果列表，每项为 (box, text, confidence)。
            img_w: 图片宽度（像素，保留参数兼容）。
            img_h: 图片高度（像素，保留参数兼容）。

        Returns:
            [{speaker, text_source, text_cn}, ...] 按气泡 Y 坐标从上到下排列。
        """
        # 1. 构建文本块，按 Y 排序
        blocks = [self._build_block(box, text) for box, text, _ in ocr_blocks]
        if not blocks:
            return []

        blocks.sort(key=lambda b: b["y_center"])

        # 2. 纵向间距切分气泡
        bubbles = self.split_into_bubbles(blocks)

        if self.debug_coordinates:
            print(f"  [DEBUG] 共切分出 {len(bubbles)} 个气泡")

        # 3. 逐气泡：首行语种定左右 → 语种聚合分离原文/译文
        results: List[Dict[str, str]] = []

        for bubble in bubbles:
            if not bubble:
                continue

            first_line_text = bubble[0]["text"]
            english_text, chinese_text = self.group_by_language(bubble)

            # 黄金准则：首行含中文 → 左说话人（蓝字头），首行不含中文 → 右说话人（绿字头）
            # 左说话人视角：看到的是对方的英文原文 + 自己的中文翻译
            # 右说话人视角：看到的是对方的中文原文 + 自己的英文翻译
            if self.is_chinese(first_line_text):
                # 左说话人：原文 = 英文（对方说的），译文 = 中文（翻译给自己看）
                speaker = "左说话人"
                text_source = english_text
                text_cn = chinese_text
            else:
                # 右说话人：原文 = 中文（对方说的），译文 = 英文（翻译给自己看）
                speaker = "右说话人"
                text_source = chinese_text
                text_cn = english_text

            if self.debug_coordinates:
                side_mark = "左(蓝)" if self.is_chinese(first_line_text) else "右(绿)"
                print(f"  [DEBUG] 气泡首行: '{first_line_text[:30]}' → {side_mark} | "
                      f"原文: '{english_text[:40]}' | 译文: '{chinese_text[:40]}'")

            if text_source or text_cn:
                results.append({
                    "speaker": speaker,
                    "text_source": text_source,
                    "text_cn": text_cn,
                    "_y_center": bubble[0]["y_center"],
                })

        # 4. 清理内部字段
        for r in results:
            r.pop("_y_center", None)

        return results
