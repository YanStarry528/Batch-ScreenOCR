import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from typing import List, Dict, Any
import cv2

class HumanVerifierApp:
    def __init__(self, root: tk.Tk, samples: List[Dict[str, Any]], on_save_callback):
        self.root = root
        self.root.title("开源批量图片OCR工具 - 人工校对工作台")
        self.root.geometry("1200x800")
        
        # 只校对未被去重且处理过的有效图片
        self.samples = [s for s in samples if not s.get("is_duplicate", False)]
        self.current_idx = 0
        self.on_save_callback = on_save_callback

        if not self.samples:
            messagebox.showinfo("提示", "没有有效的数据需要校对！")
            self.root.destroy()
            return

        self._setup_ui()
        self._load_sample()

    def _setup_ui(self):
        # 左右分栏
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

        # 源语言输入框
        ttk.Label(self.right_frame, text="【源语言识别原文】(上方区域):").pack(anchor=tk.W, padx=10)
        self.src_text = tk.Text(self.right_frame, height=8, font=("Consolas", 11))
        self.src_text.pack(fill=tk.X, padx=10, pady=5)

        # 中文翻译输入框
        ttk.Label(self.right_frame, text="【机器翻译中文结果】(下方区域):").pack(anchor=tk.W, padx=10)
        self.tgt_text = tk.Text(self.right_frame, height=8, font=("微软雅黑", 11))
        self.tgt_text.pack(fill=tk.X, padx=10, pady=5)

        # 底部导航按钮
        self.btn_frame = ttk.Frame(self.right_frame)
        self.btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20, padx=10)

        ttk.Button(self.btn_frame, text="◄ 上一张", command=self._prev_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(self.btn_frame, text="下一张 ►", command=self._next_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(self.btn_frame, text="💾 保存并导出最终台账", command=self._save_and_exit, style="Accent.TButton").pack(side=tk.RIGHT, padx=5)

    def _load_sample(self):
        if 0 <= self.current_idx < len(self.samples):
            sample = self.samples[self.current_idx]
            
            # 更新元数据展示
            detected = sample.get("detected_lang", "")
            lang_info = f"  |  检测语种: {detected}" if detected else ""
            self.meta_label.config(text=f"当前进度: {self.current_idx + 1} / {len(self.samples)}  |  目录语种: {sample['language']}{lang_info}  |  环境: {sample['env']}")
            
            # 更新文本框
            self.src_text.delete("1.0", tk.END)
            self.src_text.insert(tk.END, sample["text_source"])
            self.tgt_text.delete("1.0", tk.END)
            self.tgt_text.insert(tk.END, sample["text_cn"])

            # 异步动态缩放加载图片防止卡顿
            import numpy as np
            img_path = sample["img_path"]
            try:
                cv_img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"UI加载图片失败: {e}")
                cv_img = None
            if cv_img is not None:
                # 调整图片大小以适配 UI 窗口
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                h, w, _ = cv_img.shape
                aspect_ratio = w / h
                new_h = 700
                new_w = int(new_h * aspect_ratio)
                cv_img = cv2.resize(cv_img, (new_w, new_h))
                
                self.pil_img = Image.fromarray(cv_img)
                self.tk_img = ImageTk.PhotoImage(self.pil_img)
                self.img_label.config(image=self.tk_img)

    def _save_current_changes(self):
        """暂存用户当前的修改修改"""
        if 0 <= self.current_idx < len(self.samples):
            self.samples[self.current_idx]["text_source"] = self.src_text.get("1.0", tk.END).strip()
            self.samples[self.current_idx]["text_cn"] = self.tgt_text.get("1.0", tk.END).strip()

    def _prev_sample(self):
        self._save_current_changes()
        if self.current_idx > 0:
            self.current_idx -= 1
            self._load_sample()

    def _next_sample(self):
        self._save_current_changes()
        if self.current_idx < len(self.samples) - 1:
            self.current_idx += 1
            self._load_sample()
        else:
            messagebox.showinfo("提示", "已经是最后一张截图了！")

    def _save_and_exit(self):
        self._save_current_changes()
        self.on_save_callback(self.samples)
        messagebox.showinfo("成功", "校对台账已同步导出！")
        self.root.destroy()