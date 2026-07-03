# ============================================================
# 必须在 ALL imports 之前设置，彻底禁用 PaddlePaddle OneDNN 后端
# 修复 PaddlePaddle 3.x fused_conv2d + OneDNN 兼容性错误
# ============================================================
import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["KMP_AFFINITY"] = "disabled"
os.environ["OMP_NUM_THREADS"] = "1"

import yaml
import argparse
from pathlib import Path
import tkinter as tk
from core.scanner import DirectoryScanner
from core.processor import DataProcessor
from core.ocr_engine import DualZoneOCREngine
from core.exporter import DataExporter
from ui.verifier import HumanVerifierApp

def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description="Batch Screen OCR Automation Platform")
    parser.add_argument("--input", type=str, required=True, help="输入图片根目录")
    parser.add_argument("--config", type=str, default="./config/config.yaml", help="配置文件路径")
    parser.add_argument("--no-ui", action="store_true", help="静默模式，不启动人工校对可视化UI")
    args = parser.parse_args()

    # 1. 加载配置
    config = load_config(args.config)
    
    # 2. 扫描目录
    print("[1/5] 开始递归目录扫描...")
    scanner = DirectoryScanner(config)
    samples = scanner.scan(args.input)
    print(f"扫描完毕，共发现 {len(samples)} 张图片文件。")

    # 3. 去重过滤
    print("[2/5] 开始执行数据去重与清洗...")
    processor = DataProcessor(config)
    samples = processor.image_deduplication(samples)
    active_samples = [s for s in samples if not s["is_duplicate"]]
    print(f"数据清洗完毕。有效独立样本: {len(active_samples)} 个，完全重复样本: {len(samples) - len(active_samples)} 个。")

    # 4. 执行 OCR（Panel 区域提取 / CJK 字符分流回退）
    ocr_engine = DualZoneOCREngine(config)
    panels_config = ocr_engine._panels  # preset 或手动 panels 都在这里

    if panels_config:
        # Panel 模式：按配置的区域裁剪 → 每个 panel 生成一行
        print(f"[3/5] 启动 OCR 引擎（Panel 区域模式，{len(panels_config)} 个 panel/图）...")
        expanded_samples = []
        for idx, sample in enumerate(active_samples):
            print(f" -> 正在处理 [{idx+1}/{len(active_samples)}]: {sample['filename']}")
            panel_results = ocr_engine.extract_by_panels(sample["img_path"])
            for pr in panel_results:
                new_sample = {k: v for k, v in sample.items()}
                new_sample["speaker"] = pr["speaker"]
                new_sample["text_source"] = pr["text_source"]
                new_sample["text_cn"] = pr["text_cn"]
                lang_code, lang_name = ocr_engine.detect_source_language(pr["text_source"])
                new_sample["detected_lang"] = lang_name
                expanded_samples.append(new_sample)
        samples = expanded_samples
        avg_per_img = len(samples) / len(active_samples) if active_samples else 0
        print(f"Panel/Bubble 展开完成，共 {len(samples)} 条记录（{len(active_samples)} 张图，平均 {avg_per_img:.1f} 条/图）。")
    else:
        # 回退：CJK 字符分流模式（兼容未配置 extraction 段的旧配置）
        print("[3/5] 启动 OCR 引擎（CJK 字符分流回退模式）...")
        prev_source = ""
        prev_cjk = ""
        for idx, sample in enumerate(active_samples):
            print(f" -> 正在处理 [{idx+1}/{len(active_samples)}]: {sample['filename']}")
            src_txt, cn_txt = ocr_engine.extract_dual_text(
                sample["img_path"],
                prev_source=prev_source,
                prev_cjk=prev_cjk,
            )
            sample["text_source"] = src_txt
            sample["text_cn"] = cn_txt
            prev_source = src_txt
            prev_cjk = cn_txt
            lang_code, lang_name = ocr_engine.detect_source_language(src_txt)
            sample["detected_lang"] = lang_name

        # 整合回总样本列表（仅回退模式需要）
        final_map = {s["img_path"]: s for s in active_samples}
        for s in samples:
            if s["img_path"] in final_map:
                s["text_source"] = final_map[s["img_path"]]["text_source"]
                s["text_cn"] = final_map[s["img_path"]]["text_cn"]
                s["detected_lang"] = final_map[s["img_path"]].get("detected_lang", "")

    # 5. 可视化人工校对与导出
    output_dir = config.get("global", {}).get("output_dir", "./data/output")

    def save_action(final_verified_data):
        if panels_config:
            # Panel 模式：用 (img_path, speaker) 复合键匹配
            verified_map = {(item["img_path"], item.get("speaker", "")): item for item in final_verified_data}
            for s in samples:
                key = (s["img_path"], s.get("speaker", ""))
                if key in verified_map:
                    s["text_source"] = verified_map[key]["text_source"]
                    s["text_cn"] = verified_map[key]["text_cn"]
        else:
            verified_map = {item["img_path"]: item for item in final_verified_data}
            for s in samples:
                if s["img_path"] in verified_map:
                    s["text_source"] = verified_map[s["img_path"]]["text_source"]
                    s["text_cn"] = verified_map[s["img_path"]]["text_cn"]
        DataExporter.export(samples, output_dir, "ocr_test_matrix")
        if config.get("global", {}).get("export_txt", False):
            DataExporter.export_txt(samples, output_dir, "ocr_test_matrix")
            DataExporter.export_concat_txt(samples, output_dir, "ocr_test_matrix")

    if args.no_ui:
        print("[4/5] 运行模式: 静默模式，跳过 UI 校对。")
        print("[5/5] 正在直接导出数据结构...")
        DataExporter.export(samples, output_dir, "ocr_test_matrix")
        if config.get("global", {}).get("export_txt", False):
            DataExporter.export_txt(samples, output_dir, "ocr_test_matrix")
            DataExporter.export_concat_txt(samples, output_dir, "ocr_test_matrix")
    else:
        print("[4/5] 运行模式: 交互模式，拉起可视化校对工单...")
        is_bubble = (panels_config and len(panels_config) == 1
                     and panels_config[0].get("mode") == "bubble")
        root = tk.Tk()
        app = HumanVerifierApp(root, samples, on_save_callback=save_action,
                               bubble_mode=is_bubble)
        root.mainloop()

if __name__ == "__main__":
    main()