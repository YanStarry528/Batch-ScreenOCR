"""
气泡检测与逐气泡独立 OCR 提取模块。

针对"左右对话"格式的翻译 App 截图：
  1. 检测白色圆角气泡区域（按 Y 坐标从上到下排序）
  2. 逐气泡裁剪 → 独立 OCR → 按垂直位置分离原文/译文
  3. 完全不依赖全图文本框归属，杜绝交叉污染
"""

import cv2
import numpy as np
import re
from typing import Dict, Any, List


class BubbleDetector:
    """检测截图中的白色圆角对话气泡，逐气泡独立 OCR 提取原文/译文。

    每个气泡独立处理：
      - 裁剪气泡区域 → PaddleOCR 识别
      - 气泡内按 Y 坐标排序文本行
      - 上方行 = 原文（彩色文字），下方行 = 译文（黑色文字）
      - 单行 = 仅原文，无译文
    """

    def __init__(self, config: Dict[str, Any]):
        bubble_cfg = config.get("bubble_detection", {})
        self.white_threshold = bubble_cfg.get("white_threshold", 240)
        self.min_bubble_area = bubble_cfg.get("min_bubble_area", 5000)
        self.morph_kernel_size = bubble_cfg.get("morph_kernel_size", 7)
        self.aspect_range = bubble_cfg.get("aspect_ratio_range", [0.3, 3.0])
        self.exclusion_top = bubble_cfg.get("exclusion_top", 0.05)
        self.exclusion_bottom = bubble_cfg.get("exclusion_bottom", 0.10)
        # 噪声过滤配置引用
        noise_cfg = config.get("ui_noise_filter", {})
        self._noise_enabled = noise_cfg.get("enabled", True)
        self._exclusion_patterns = noise_cfg.get("exclusion_patterns", [])
        self._anchors = noise_cfg.get("anchor_markers") or noise_cfg.get("anchor_marker", "") or []
        if isinstance(self._anchors, str):
            self._anchors = [self._anchors] if self._anchors else []

    # ──────────── 气泡检测 ────────────

    def detect_bubbles(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """检测图片中的白色圆角气泡区域，按 Y 坐标从上到下排序。"""
        img_h = img.shape[0]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        _, binary = cv2.threshold(gray, self.white_threshold, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morph_kernel_size, self.morph_kernel_size),
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bubbles = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h

            if area < self.min_bubble_area:
                continue
            aspect = w / h if h > 0 else 0
            if aspect < self.aspect_range[0] or aspect > self.aspect_range[1]:
                continue
            cy = y + h / 2
            if cy / img_h < self.exclusion_top or cy / img_h > (1.0 - self.exclusion_bottom):
                continue

            # 扩展边距，确保气泡圆角和尾部文字不被裁剪
            margin = 8
            bx = max(0, x - margin)
            by = max(0, y - margin)
            bw = min(img.shape[1] - bx, w + 2 * margin)
            bh = min(img.shape[0] - by, h + 2 * margin)

            bubbles.append({
                "bbox": (x, y, w, h),
                "crop_bbox": (bx, by, bw, bh),
                "center": (x + w / 2, y + h / 2),
                "area": area,
            })

        bubbles.sort(key=lambda b: b["bbox"][1])
        return bubbles

    # ──────────── 逐气泡独立 OCR ────────────

    def _ocr_bubble(self, img: np.ndarray, bubble: Dict, ocr_engine) -> tuple:
        """对单个气泡裁剪区域做 OCR，按 Y 坐标分离原文/译文。

        Returns:
            (text_source, text_cn, is_left_bubble)
        """
        bx, by, bw, bh = bubble["crop_bbox"]
        crop = img[by:by + bh, bx:bx + bw]
        if crop.size == 0:
            return "", "", False

        # 气泡内独立 OCR
        try:
            result = ocr_engine.ocr.ocr(crop, cls=True)
        except Exception as e:
            print(f"    气泡 OCR 错误: {e}")
            return "", "", False

        if not result or not result[0]:
            return "", "", False

        _RE_TIME = re.compile(r"^\d{2}:\d{2}$")
        # 收集有效文本行：(text, y_center, is_colored)
        lines = []

        for line in result[0]:
            box = line[0]
            text = line[1][0].strip()
            confidence = line[1][1]

            if confidence < ocr_engine.min_confidence or not text:
                continue
            if _RE_TIME.match(text):
                continue

            # 噪声过滤
            if ocr_engine._noise_enabled:
                if ocr_engine._matches_exclusion(text):
                    continue

            # 文本框在裁剪区域内的 Y 中心
            ys = [p[1] for p in box]
            y_center = sum(ys) / len(ys)

            # 判断文字颜色：采样文本框中心像素的 HSV 饱和度
            box_pts = np.array(box, dtype=np.int32)
            bx2, by2, bw2, bh2 = cv2.boundingRect(box_pts)
            if bw2 > 0 and bh2 > 0:
                sample_region = crop[by2:by2 + bh2, bx2:bx2 + bw2]
                if sample_region.size > 0:
                    hsv = cv2.cvtColor(sample_region, cv2.COLOR_BGR2HSV)
                    # 过滤白色气泡背景像素
                    non_white = hsv[(hsv[:, :, 1] > 30) | (hsv[:, :, 2] < 200)]
                    if len(non_white) > 0:
                        avg_s = np.mean(non_white[:, 1])
                        is_colored = avg_s > 40
                    else:
                        is_colored = False
                else:
                    is_colored = False
            else:
                is_colored = False

            lines.append({
                "text": text,
                "y_center": y_center,
                "is_colored": is_colored,
            })

        if not lines:
            return "", "", False

        # 按 Y 坐标排序
        lines.sort(key=lambda l: l["y_center"])

        # 分离原文（彩色/上方）和译文（暗色/下方）
        source_lines = []
        cn_lines = []

        if len(lines) == 1:
            # 单行：直接作为原文
            source_lines.append(lines[0]["text"])
        else:
            # 多行：按彩色/暗色分类
            for l in lines:
                if l["is_colored"]:
                    source_lines.append(l["text"])
                else:
                    cn_lines.append(l["text"])

            # 兜底：如果全部被归为一类，则上半=原文，下半=译文
            if not source_lines:
                mid = len(lines) // 2
                source_lines = [l["text"] for l in lines[:mid]]
                cn_lines = [l["text"] for l in lines[mid:]]
            elif not cn_lines:
                mid = len(lines) // 2
                cn_lines = [l["text"] for l in lines[mid:]]
                source_lines = [l["text"] for l in lines[:mid]]

        text_source = " ".join(source_lines)
        text_cn = " ".join(cn_lines)

        # 判断左右
        bx_orig = bubble["bbox"][0]
        bw_orig = bubble["bbox"][2]
        is_left = (bx_orig + bw_orig / 2) < img.shape[1] / 2

        return text_source, text_cn, is_left

    # ──────────── 主入口 ────────────

    def extract_bubble_text(
        self,
        img_path: str,
        ocr_engine,
    ) -> List[Dict[str, str]]:
        """逐气泡独立 OCR，输出每条对话的原文与译文。

        Returns:
            [{speaker, text_source, text_cn}, ...] 按气泡从上到下排列。
        """
        # 1. 加载图片
        try:
            img = cv2.imdecode(
                np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        except Exception as e:
            print(f" 读取图片失败: {img_path}, 错误: {e}")
            return []

        if img is None:
            print(f" 图片解码为空，跳过: {img_path}")
            return []

        # 2. 检测气泡
        bubbles = self.detect_bubbles(img)
        if not bubbles:
            print(f"  未检测到任何气泡，回退到整图 CJK 分流模式")
            src, cn = ocr_engine.extract_dual_text(img_path)
            if src or cn:
                return [{"speaker": "", "text_source": src, "text_cn": cn}]
            return []

        print(f"  检测到 {len(bubbles)} 个对话气泡")

        # 3. 逐气泡独立 OCR
        from core.processor import DataProcessor

        results: List[Dict[str, str]] = []
        for i, bubble in enumerate(bubbles):
            text_source, text_cn, is_left = self._ocr_bubble(img, bubble, ocr_engine)

            if not text_source and not text_cn:
                continue

            speaker = "左说话人" if is_left else "右说话人"

            # 锚点清理
            if ocr_engine._noise_enabled and self._anchors:
                text_source = ocr_engine._clean_bleed(text_source)
                text_cn = ocr_engine._clean_bleed(text_cn)

            text_source = DataProcessor.clean_text(text_source)
            text_cn = DataProcessor.clean_text(text_cn)

            results.append({
                "speaker": speaker,
                "text_source": text_source,
                "text_cn": text_cn,
            })

        return results
