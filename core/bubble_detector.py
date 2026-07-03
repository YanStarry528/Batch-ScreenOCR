"""
气泡检测与颜色分类模块。

针对"左右对话"格式的翻译 App 截图，通过检测白色圆角气泡实现独立分组，
再按气泡内文字颜色区分原文（上方彩色）与译文（下方黑色）。
"""

import cv2
import numpy as np
from typing import Dict, Any, List


class BubbleDetector:
    """检测截图中的白色圆角对话气泡，并按颜色对内部文字进行原文/译文分类。

    识别规则：
      - 以白色圆角气泡为独立分组，不按图片中线切分
      - 气泡内上方彩色文字 = 原文，下方黑色文字 = 译文
      - 绿色上层 = 英文原文 + 中文译文
      - 蓝色上层 = 中文原文 + 英文译文
      - 仅单行文字的气泡无译文，正常提取原文
    """

    # 气泡颜色 → 说话人标签映射
    _GREEN_SPEAKER = "绿色气泡(右)"
    _BLUE_SPEAKER = "蓝色气泡(左)"

    def __init__(self, config: Dict[str, Any]):
        bubble_cfg = config.get("bubble_detection", {})
        self.white_threshold = bubble_cfg.get("white_threshold", 240)
        self.min_bubble_area = bubble_cfg.get("min_bubble_area", 5000)
        self.morph_kernel_size = bubble_cfg.get("morph_kernel_size", 7)
        self.aspect_range = bubble_cfg.get("aspect_ratio_range", [0.3, 3.0])
        self.exclusion_top = bubble_cfg.get("exclusion_top", 0.05)
        self.exclusion_bottom = bubble_cfg.get("exclusion_bottom", 0.10)
        # HSV 颜色范围
        h_ranges = bubble_cfg.get("color_h_ranges", {})
        self.h_green = h_ranges.get("green", [35, 85])
        self.h_blue = h_ranges.get("blue", [90, 150])
        # 噪声过滤配置引用
        noise_cfg = config.get("ui_noise_filter", {})
        self._noise_enabled = noise_cfg.get("enabled", True)
        self._exclusion_patterns = noise_cfg.get("exclusion_patterns", [])
        self._anchors = noise_cfg.get("anchor_markers") or noise_cfg.get("anchor_marker", "") or []
        if isinstance(self._anchors, str):
            self._anchors = [self._anchors] if self._anchors else []

    # ──────────── 气泡检测 ────────────

    def detect_bubbles(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """检测图片中的白色圆角气泡区域。

        Args:
            img: BGR 格式的原始图片 (H, W, 3)。

        Returns:
            按 Y 坐标从上到下排序的气泡列表，每项含 bbox, center, area 等信息。
        """
        img_h = img.shape[0]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 二值化：提取白色区域
        _, binary = cv2.threshold(gray, self.white_threshold, 255, cv2.THRESH_BINARY)

        # 形态学闭运算：连接气泡主体与尾部小三角，弥合圆角附近的空隙
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morph_kernel_size, self.morph_kernel_size),
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 查找外部轮廓
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bubbles = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h

            # 面积过滤
            if area < self.min_bubble_area:
                continue
            # 宽高比过滤
            aspect = w / h if h > 0 else 0
            if aspect < self.aspect_range[0] or aspect > self.aspect_range[1]:
                continue
            # 排除区域过滤：气泡中心不应在顶部/底部 UI 区域
            cy = y + h / 2
            if cy / img_h < self.exclusion_top or cy / img_h > (1.0 - self.exclusion_bottom):
                continue

            bubbles.append({
                "bbox": (x, y, w, h),
                "center": (x + w / 2, y + h / 2),
                "area": area,
            })

        # 按 Y 坐标从上到下排序
        bubbles.sort(key=lambda b: b["bbox"][1])
        return bubbles

    # ──────────── 颜色分类 ────────────

    def classify_text_color(self, img: np.ndarray, box) -> str:
        """对单个 OCR 文本框区域做颜色分类。

        采样文本框内的非白色像素，在 HSV 空间下判断主导色调。

        Args:
            img: BGR 格式的完整图片。
            box: PaddleOCR 返回的 4 点坐标 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]。

        Returns:
            "green" | "blue" | "black" | "unknown"
        """
        pts = np.array(box, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        # 确保裁剪区域有效
        if w <= 0 or h <= 0:
            return "unknown"

        crop = img[y:y + h, x:x + w]
        if crop.size == 0:
            return "unknown"

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # 创建掩码：排除白色背景和接近白色的像素
        # 白色在 HSV 中表现为低饱和度 + 高亮度
        lower_white = np.array([0, 0, 200], dtype=np.uint8)
        upper_white = np.array([180, 30, 255], dtype=np.uint8)
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        non_white_mask = cv2.bitwise_not(white_mask)

        # 再排除极暗像素（接近纯黑背景）
        lower_black = np.array([0, 0, 0], dtype=np.uint8)
        upper_black = np.array([180, 255, 60], dtype=np.uint8)
        black_mask = cv2.inRange(hsv, lower_black, upper_black)
        valid_mask = cv2.bitwise_and(non_white_mask, cv2.bitwise_not(black_mask))

        if cv2.countNonZero(valid_mask) < 10:
            # 有效彩色像素太少 → 判定为黑色/灰色文字
            return "black"

        # 提取有效像素的色调
        hue = hsv[:, :, 0][valid_mask > 0]
        sat = hsv[:, :, 1][valid_mask > 0]
        val = hsv[:, :, 2][valid_mask > 0]

        if len(hue) == 0:
            return "black"

        # 低饱和度 → 灰色/黑色文字（译文）
        avg_sat = np.mean(sat)
        avg_val = np.mean(val)
        if avg_sat < 30:
            return "black"
        if avg_val < 80:
            return "black"

        # 计算落在绿色/蓝色色调范围内的像素比例
        avg_hue = np.median(hue)  # 用中位数避免离群值影响

        if self.h_green[0] <= avg_hue <= self.h_green[1]:
            return "green"
        elif self.h_blue[0] <= avg_hue <= self.h_blue[1]:
            return "blue"

        # 兜底：根据饱和度判断是否为彩色
        if avg_sat > 50:
            return "green" if avg_hue < 90 else "blue"

        return "black"

    # ──────────── 文本框→气泡归属 ────────────

    @staticmethod
    def _assign_to_bubbles(
        text_items: List[Dict[str, Any]],
        bubbles: List[Dict[str, Any]],
    ) -> Dict[int, List[Dict[str, Any]]]:
        """将 OCR 文本框按中心点位置分配到对应的气泡中。

        Args:
            text_items: OCR 结果列表，每项含 box, text, confidence, center。
            bubbles: detect_bubbles() 返回的气泡列表。

        Returns:
            {bubble_index: [text_item, ...]}
        """
        assignment: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(bubbles))}
        orphan: List[Dict[str, Any]] = []  # 不属于任何气泡的文本

        for item in text_items:
            cx, cy = item["center"]
            assigned = False
            for i, b in enumerate(bubbles):
                bx, by, bw, bh = b["bbox"]
                if bx <= cx <= bx + bw and by <= cy <= by + bh:
                    assignment[i].append(item)
                    assigned = True
                    break
            if not assigned:
                orphan.append(item)

        # 尝试将孤儿文本分配给最近的气泡（扩展 10% 边界容差）
        for item in orphan:
            cx, cy = item["center"]
            best_i, best_dist = -1, float("inf")
            for i, b in enumerate(bubbles):
                bx, by, bw, bh = b["bbox"]
                # 扩展 20% 边界
                margin_x, margin_y = bw * 0.2, bh * 0.2
                ex = bx - margin_x
                ey = by - margin_y
                ew = bw + 2 * margin_x
                eh = bh + 2 * margin_y
                if ex <= cx <= ex + ew and ey <= cy <= ey + eh:
                    dist = abs(cx - (bx + bw / 2)) + abs(cy - (by + bh / 2))
                    if dist < best_dist:
                        best_dist, best_i = dist, i
            if best_i >= 0:
                assignment[best_i].append(item)

        return assignment

    # ──────────── 主入口 ────────────

    def extract_bubble_text(
        self,
        img_path: str,
        ocr_engine,
    ) -> List[Dict[str, str]]:
        """对一张截图做气泡检测 + 颜色分类 + OCR 提取，输出每条对话的原文与译文。

        Args:
            img_path: 图片路径。
            ocr_engine: DualZoneOCREngine 实例，提供 .ocr 和噪声过滤方法。

        Returns:
            [{speaker, text_source, text_cn}, ...] 按气泡从上到下排列。
            气泡数为 0 时返回空列表。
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

        img_w = img.shape[1]

        # 2. 检测气泡
        bubbles = self.detect_bubbles(img)
        if not bubbles:
            print(f"  未检测到任何气泡，回退到整图 CJK 分流模式")
            # 回退：使用 ocr_engine 的整图 CJK 分流
            src, cn = ocr_engine.extract_dual_text(img_path)
            if src or cn:
                return [{"speaker": "", "text_source": src, "text_cn": cn}]
            return []

        print(f"  检测到 {len(bubbles)} 个对话气泡")

        # 3. 全图 OCR
        try:
            result = ocr_engine.ocr.ocr(img, cls=True)
        except Exception as e:
            print(f"  OCR 运行错误: {e}")
            return []

        if not result or not result[0]:
            return []

        # 4. 整理 OCR 文本框（含过滤）
        import re
        _RE_TIME = re.compile(r"^\d{2}:\d{2}$")
        text_items: List[Dict[str, Any]] = []
        for line in result[0]:
            box = line[0]
            text = line[1][0].strip()
            confidence = line[1][1]

            if confidence < ocr_engine.min_confidence or not text:
                continue
            if _RE_TIME.match(text):
                continue

            # 复用 ocr_engine 的噪声过滤
            if ocr_engine._noise_enabled:
                if ocr_engine._matches_exclusion(text):
                    continue

            # 计算文本框中心点（全图坐标）
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)

            text_items.append({
                "box": box,
                "text": text,
                "confidence": confidence,
                "center": (cx, cy),
            })

        if not text_items:
            return []

        # 5. 文本框 → 气泡归属
        assignment = self._assign_to_bubbles(text_items, bubbles)

        # 6. 逐气泡分类原文/译文
        results: List[Dict[str, str]] = []
        for i, bubble in enumerate(bubbles):
            items = assignment.get(i, [])
            if not items:
                continue

            # 按 Y 坐标排序（气泡内从上到下）
            items.sort(key=lambda it: it["center"][1])

            colored_texts: List[str] = []
            black_texts: List[str] = []
            bubble_color = "unknown"

            for it in items:
                color = self.classify_text_color(img, it["box"])
                if color in ("green", "blue"):
                    colored_texts.append(it["text"])
                    if bubble_color == "unknown":
                        bubble_color = color
                else:
                    black_texts.append(it["text"])

            text_source = " ".join(colored_texts)
            text_cn = " ".join(black_texts)

            # 无有效文本则跳过
            if not text_source and not text_cn:
                continue

            # 确定 speaker 标签
            if bubble_color == "green":
                speaker = self._GREEN_SPEAKER
            elif bubble_color == "blue":
                speaker = self._BLUE_SPEAKER
            else:
                # 无法判断颜色时，根据气泡 X 位置猜测（左半 = 蓝色，右半 = 绿色）
                bx, _, _, _ = bubble["bbox"]
                if bx + bubble["bbox"][2] / 2 < img_w / 2:
                    speaker = self._BLUE_SPEAKER
                else:
                    speaker = self._GREEN_SPEAKER

            # 锚点清理
            if ocr_engine._noise_enabled and self._anchors:
                text_source = ocr_engine._clean_bleed(text_source)
                text_cn = ocr_engine._clean_bleed(text_cn)

            # 文本清洗
            from core.processor import DataProcessor
            text_source = DataProcessor.clean_text(text_source)
            text_cn = DataProcessor.clean_text(text_cn)

            results.append({
                "speaker": speaker,
                "text_source": text_source,
                "text_cn": text_cn,
            })

        return results
