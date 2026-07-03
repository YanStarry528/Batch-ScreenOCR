import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from typing import List, Dict, Any
import cv2


class HumanVerifierApp:
    def __init__(self, root: tk.Tk, samples: List[Dict[str, Any]], on_save_callback,
                 bubble_mode: bool = False):
        self.root = root
        self.root.title("开源批量图片OCR工具 - 人工校对工作台")
        self.root.geometry("1200x800")

        self.on_save_callback = on_save_callback
        self.bubble_mode = bubble_mode

        # 只校对未被去重且处理过的有效图片
        active = [s for s in samples if not s.get("is_duplicate", False)]

        if self.bubble_mode:
            # 气泡模式：按图片聚合，左右说话人各自合并
            self.display_groups = self._build_bubble_groups(active)
            self.samples = active  # 保留原始 records 用于回写
        else:
            self.display_groups = active
            self.samples = active

        self.current_idx = 0

        if not self.display_groups:
            messagebox.showinfo("提示", "没有有效的数据需要校对！")
            self.root.destroy()
            return

        self._setup_ui()
        self._load_sample()

    # ──────────── 气泡模式：按图片聚合 ────────────

    @staticmethod
    def _build_bubble_groups(samples: List[Dict]) -> List[Dict]:
        """将气泡模式的逐条 record 按 img_path 聚合为每图一组。

        每组包含：左说话人的原文/译文、右说话人的原文/译文。
        """
        from collections import OrderedDict
        groups = OrderedDict()
        for s in samples:
            key = s["img_path"]
            if key not in groups:
                groups[key] = {
                    "img_path": key,
                    "language": s.get("language", ""),
                    "env": s.get("env", ""),
                    "detected_lang": s.get("detected_lang", ""),
                    "left_source": [],
                    "left_cn": [],
                    "right_source": [],
                    "right_cn": [],
                    "_records": [],  # 原始 record 引用，用于回写
                }
            speaker = s.get("speaker", "")
            if "左" in speaker:
                if s.get("text_source"):
                    groups[key]["left_source"].append(s["text_source"])
                if s.get("text_cn"):
                    groups[key]["left_cn"].append(s["text_cn"])
            else:
                if s.get("text_source"):
                    groups[key]["right_source"].append(s["text_source"])
                if s.get("text_cn"):
                    groups[key]["right_cn"].append(s["text_cn"])
            groups[key]["_records"].append(s)

        result = []
        for g in groups.values():
            g["left_source"] = "\n---\n".join(g["left_source"]) if g["left_source"] else ""
            g["left_cn"] = "\n---\n".join(g["left_cn"]) if g["left_cn"] else ""
            g["right_source"] = "\n---\n".join(g["right_source"]) if g["right_source"] else ""
            g["right_cn"] = "\n---\n".join(g["right_cn"]) if g["right_cn"] else ""
            result.append(g)
        return result

    # ──────────── UI 搭建 ────────────

    def _setup_ui(self):
        self.paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧：图片展示区
        self.left_frame = ttk.LabelFrame(self.paned, text=" 原始截图 ")
        self.paned.add(self.left_frame, weight=3)
        self.img_label = ttk.Label(self.left_frame)
        self.img_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 右侧：文本修改编辑区
        self.right_frame = ttk.LabelFrame(self.paned, text=" OCR 识别结果校对 ")
        self.paned.add(self.right_frame, weight=2)

        # 元信息
        self.meta_label = ttk.Label(self.right_frame, text="", font=("Arial", 11, "bold"))
        self.meta_label.pack(anchor=tk.W, padx=10, pady=10)

        if self.bubble_mode:
            self._setup_bubble_text_boxes()
        else:
            self._setup_normal_text_boxes()

        # 底部导航按钮
        self.btn_frame = ttk.Frame(self.right_frame)
        self.btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20, padx=10)

        ttk.Button(self.btn_frame, text="◄ 上一张", command=self._prev_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(self.btn_frame, text="下一张 ►", command=self._next_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(self.btn_frame, text="💾 保存并导出最终台账", command=self._save_and_exit,
                   style="Accent.TButton").pack(side=tk.RIGHT, padx=5)

    def _setup_normal_text_boxes(self):
        """普通模式：2 个文本框（原文 + 译文）。"""
        ttk.Label(self.right_frame, text="【源语言识别原文】(上方区域):").pack(anchor=tk.W, padx=10)
        self.src_text = tk.Text(self.right_frame, height=8, font=("Consolas", 11))
        self.src_text.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(self.right_frame, text="【机器翻译中文结果】(下方区域):").pack(anchor=tk.W, padx=10)
        self.tgt_text = tk.Text(self.right_frame, height=8, font=("微软雅黑", 11))
        self.tgt_text.pack(fill=tk.X, padx=10, pady=5)

        # bubble 模式用的 4 框置空
        self.left_src_text = None
        self.left_cn_text = None
        self.right_src_text = None
        self.right_cn_text = None

    def _setup_bubble_text_boxes(self):
        """气泡模式：4 个文本框垂直排列（左原文 → 左译文 → 右原文 → 右译文）。"""
        box_height = 5

        ttk.Label(self.right_frame, text="【左说话人 原文】:", foreground="blue").pack(anchor=tk.W, padx=10)
        self.left_src_text = tk.Text(self.right_frame, height=box_height, font=("Consolas", 11))
        self.left_src_text.pack(fill=tk.X, padx=10, pady=(0, 5))

        ttk.Label(self.right_frame, text="【左说话人 译文】:", foreground="blue").pack(anchor=tk.W, padx=10)
        self.left_cn_text = tk.Text(self.right_frame, height=box_height, font=("微软雅黑", 11))
        self.left_cn_text.pack(fill=tk.X, padx=10, pady=(0, 8))

        ttk.Separator(self.right_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=4)

        ttk.Label(self.right_frame, text="【右说话人 原文】:", foreground="green").pack(anchor=tk.W, padx=10)
        self.right_src_text = tk.Text(self.right_frame, height=box_height, font=("Consolas", 11))
        self.right_src_text.pack(fill=tk.X, padx=10, pady=(0, 5))

        ttk.Label(self.right_frame, text="【右说话人 译文】:", foreground="green").pack(anchor=tk.W, padx=10)
        self.right_cn_text = tk.Text(self.right_frame, height=box_height, font=("微软雅黑", 11))
        self.right_cn_text.pack(fill=tk.X, padx=10, pady=(0, 8))

        # 普通模式用的 2 框置空
        self.src_text = None
        self.tgt_text = None

    # ──────────── 数据加载 ────────────

    def _load_sample(self):
        if 0 <= self.current_idx < len(self.display_groups):
            group = self.display_groups[self.current_idx]

            # 元信息
            detected = group.get("detected_lang", "")
            lang_info = f"  |  检测语种: {detected}" if detected else ""
            total = len(self.display_groups)
            self.meta_label.config(
                text=f"当前进度: {self.current_idx + 1} / {total}  |  "
                     f"目录语种: {group.get('language', '')}{lang_info}  |  "
                     f"环境: {group.get('env', '')}"
            )

            if self.bubble_mode:
                self.left_src_text.delete("1.0", tk.END)
                self.left_src_text.insert(tk.END, group.get("left_source", ""))
                self.left_cn_text.delete("1.0", tk.END)
                self.left_cn_text.insert(tk.END, group.get("left_cn", ""))
                self.right_src_text.delete("1.0", tk.END)
                self.right_src_text.insert(tk.END, group.get("right_source", ""))
                self.right_cn_text.delete("1.0", tk.END)
                self.right_cn_text.insert(tk.END, group.get("right_cn", ""))
            else:
                self.src_text.delete("1.0", tk.END)
                self.src_text.insert(tk.END, group.get("text_source", ""))
                self.tgt_text.delete("1.0", tk.END)
                self.tgt_text.insert(tk.END, group.get("text_cn", ""))

            # 加载图片
            import numpy as np
            img_path = group["img_path"]
            try:
                cv_img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"UI加载图片失败: {e}")
                cv_img = None
            if cv_img is not None:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                h, w, _ = cv_img.shape
                aspect_ratio = w / h
                new_h = 700
                new_w = int(new_h * aspect_ratio)
                cv_img = cv2.resize(cv_img, (new_w, new_h))

                self.pil_img = Image.fromarray(cv_img)
                self.tk_img = ImageTk.PhotoImage(self.pil_img)
                self.img_label.config(image=self.tk_img)

    # ──────────── 保存 ────────────

    def _save_current_changes(self):
        """暂存用户当前的修改。"""
        if self.current_idx < 0 or self.current_idx >= len(self.display_groups):
            return

        group = self.display_groups[self.current_idx]

        if self.bubble_mode:
            # 气泡模式：按 --- 分隔符拆分，回写原始 records
            left_src_parts = [p.strip() for p in self.left_src_text.get("1.0", tk.END).split("\n---\n")]
            left_cn_parts = [p.strip() for p in self.left_cn_text.get("1.0", tk.END).split("\n---\n")]
            right_src_parts = [p.strip() for p in self.right_src_text.get("1.0", tk.END).split("\n---\n")]
            right_cn_parts = [p.strip() for p in self.right_cn_text.get("1.0", tk.END).split("\n---\n")]

            records = group.get("_records", [])
            left_idx = 0
            right_idx = 0
            for rec in records:
                speaker = rec.get("speaker", "")
                if "左" in speaker:
                    rec["text_source"] = left_src_parts[left_idx] if left_idx < len(left_src_parts) else ""
                    rec["text_cn"] = left_cn_parts[left_idx] if left_idx < len(left_cn_parts) else ""
                    left_idx += 1
                else:
                    rec["text_source"] = right_src_parts[right_idx] if right_idx < len(right_src_parts) else ""
                    rec["text_cn"] = right_cn_parts[right_idx] if right_idx < len(right_cn_parts) else ""
                    right_idx += 1

            # 回写 display_group 聚合文本
            group["left_source"] = "\n---\n".join(
                r["text_source"] for r in records if "左" in r.get("speaker", "") and r.get("text_source"))
            group["left_cn"] = "\n---\n".join(
                r["text_cn"] for r in records if "左" in r.get("speaker", "") and r.get("text_cn"))
            group["right_source"] = "\n---\n".join(
                r["text_source"] for r in records if "左" not in r.get("speaker", "") and r.get("text_source"))
            group["right_cn"] = "\n---\n".join(
                r["text_cn"] for r in records if "左" not in r.get("speaker", "") and r.get("text_cn"))
        else:
            group["text_source"] = self.src_text.get("1.0", tk.END).strip()
            group["text_cn"] = self.tgt_text.get("1.0", tk.END).strip()

    # ──────────── 导航 ────────────

    def _prev_sample(self):
        self._save_current_changes()
        if self.current_idx > 0:
            self.current_idx -= 1
            self._load_sample()

    def _next_sample(self):
        self._save_current_changes()
        if self.current_idx < len(self.display_groups) - 1:
            self.current_idx += 1
            self._load_sample()
        else:
            messagebox.showinfo("提示", "已经是最后一张截图了！")

    def _save_and_exit(self):
        self._save_current_changes()
        # 气泡模式传回原始 samples（records 已被修改）
        self.on_save_callback(self.samples)
        messagebox.showinfo("成功", "校对台账已同步导出！")
        self.root.destroy()
