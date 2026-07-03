import json
import pandas as pd
from typing import List, Dict, Any
from pathlib import Path
from collections import defaultdict

class DataExporter:
    @staticmethod
    def export(data: List[Dict[str, Any]], output_dir: str, base_filename: str):
        if not data:
            return
        
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        # 过滤掉不需要导出的内部辅助字段（如 filename）
        df = pd.DataFrame(data)
        columns_to_keep = ["language", "detected_lang", "env", "img_path", "speaker", "text_source", "text_cn", "is_duplicate", "create_time"]
        df = df[[c for c in columns_to_keep if c in df.columns]]

        # 1. Excel 导出
        df.to_excel(out_path / f"{base_filename}.xlsx", index=False)
        # 2. CSV 导出
        df.to_csv(out_path / f"{base_filename}.csv", index=False, encoding="utf-8-sig")
        # 3. JSON 导出
        with open(out_path / f"{base_filename}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        
        # 4. Markdown 表格
        with open(out_path / f"{base_filename}.md", "w", encoding="utf-8") as f:
            f.write(df.to_markdown(index=False))
            
        print(f"所有格式数据已成功成功导出至: {out_path.resolve()}")

    @staticmethod
    def export_txt(data: List[Dict[str, Any]], output_dir: str, base_filename: str):
        """按环境分组导出 txt 文件：每种环境生成 _source.txt 和 _cn.txt。

        每张图片的识别结果用分隔标记隔开，方便阅读和评估。
        跳过重复图片（is_duplicate=True）。
        """
        if not data:
            return

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 按 env + speaker 分组，保留图片顺序
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        has_speaker = False
        for item in data:
            if item.get("is_duplicate"):
                continue
            env = item.get("env", "默认")
            speaker = item.get("speaker", "")
            if speaker:
                has_speaker = True
                group_key = f"{env}_{speaker}"
            else:
                group_key = env
            groups[group_key].append(item)

        for group_key, items in groups.items():
            safe_key = group_key.replace("/", "_").replace("\\", "_")

            # text_source（源语言/原文）
            source_lines: List[str] = []
            # text_cn（翻译/中文识别结果）
            cn_lines: List[str] = []

            for item in items:
                filename = item.get("filename", "未知文件")
                src = item.get("text_source", "")
                cn = item.get("text_cn", "")

                if src:
                    source_lines.append(f"--- {filename} ---\n{src}\n")
                if cn:
                    cn_lines.append(f"--- {filename} ---\n{cn}\n")

            if source_lines:
                src_path = out_path / f"{base_filename}_{safe_key}_source.txt"
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(source_lines))
                print(f"  已导出原文: {src_path.resolve()}")

            if cn_lines:
                cn_path = out_path / f"{base_filename}_{safe_key}_cn.txt"
                with open(cn_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(cn_lines))
                print(f"  已导出翻译: {cn_path.resolve()}")

    @staticmethod
    def export_concat_txt(data: List[Dict[str, Any]], output_dir: str, base_filename: str):
        """将所有识别/翻译结果分别拼接为一个 txt 文件，自动处理跨图重叠。

        生成两个文件：
          - {base_filename}_all_source.txt  (全部原文拼接)
          - {base_filename}_all_cn.txt      (全部翻译拼接)

        相邻图片之间可能存在截图重叠，通过 difflib 最长公共子串去重。
        """
        if not data:
            return

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 过滤重复图，按 env + filename 排序
        active = [item for item in data if not item.get("is_duplicate")]
        active.sort(key=lambda x: (x.get("env", ""), x.get("filename", "")))

        # 按 env 分组
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in active:
            env = item.get("env", "默认")
            groups[env].append(item)

        for env, items in groups.items():
            safe_env = env.replace("/", "_").replace("\\", "_")

            source_parts: List[str] = []
            cn_parts: List[str] = []
            prev_source = ""
            prev_cn = ""

            for item in items:
                src = item.get("text_source", "")
                cn = item.get("text_cn", "")

                # 跨图去重：相邻图片重叠内容裁剪
                src = DataExporter._dedupe_adjacent(src, prev_source)
                cn = DataExporter._dedupe_adjacent(cn, prev_cn)

                if src:
                    source_parts.append(src)
                if cn:
                    cn_parts.append(cn)

                prev_source = src if src else prev_source
                prev_cn = cn if cn else prev_cn

            if source_parts:
                src_path = out_path / f"{base_filename}_{safe_env}_all_source.txt"
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(" ".join(source_parts))
                print(f"  已导出全部原文: {src_path.resolve()}")

            if cn_parts:
                cn_path = out_path / f"{base_filename}_{safe_env}_all_cn.txt"
                with open(cn_path, "w", encoding="utf-8") as f:
                    f.write(" ".join(cn_parts))
                print(f"  已导出全部翻译: {cn_path.resolve()}")

    @staticmethod
    def _dedupe_adjacent(current: str, prev: str) -> str:
        """去掉当前文本中与上一张图片重叠的前缀部分。

        如果上一张文本的尾部出现在了当前文本的开头，说明是截图重叠残留，将其裁剪。
        """
        if not prev or not current:
            return current
        import difflib
        sm = difflib.SequenceMatcher(None, prev, current)
        match = sm.find_longest_match(0, len(prev), 0, len(current))
        # 重叠部分超过上一段文本的 50% 且在当前位置开头附近
        if match.size > len(prev) * 0.5 and match.b < 10:
            return current[match.b + match.size:].strip()
        return current