import os
import re
from pathlib import Path
from typing import List, Dict, Any

class DirectoryScanner:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scan_rules = config.get("scan_rules", {})
        self.lang_mapping = config.get("language_mapping", {})
        self.allowed_exts = set(self.scan_rules.get("allowed_extensions", [".jpg", ".png"]))

    def _get_file_mtime(self, path: Path) -> float:
        try:
            return path.stat().st_mtime
        except Exception:
            return 0.0

    def _extract_number(self, filename: str) -> int:
        """提取文件名中的数字用于排序，如 'case_123.png' -> 123"""
        nums = re.findall(r'\d+', filename)
        return int(nums[0]) if nums else 0

    def scan(self, root_dir: str) -> List[Dict[str, Any]]:
        root = Path(root_dir)
        samples = []
        mode = self.config.get("global", {}).get("mode", "standard")

        if not root.exists():
            raise FileNotFoundError(f"Root directory {root_dir} does not exist.")

        # 递归遍历所有文件
        for p in root.rglob("*"):
            if p.suffix.lower() not in self.allowed_exts:
                continue

            # 计算相对层级
            relative_parts = p.relative_to(root).parts
            
            # 初始化默认元数据
            language = "unknown"
            env = self.scan_rules.get("default_env", "无环境")

            if mode == "standard":
                # 标准模式：语种/环境/图片
                if len(relative_parts) >= 3:
                    language = relative_parts[0]
                    env = relative_parts[1]
                elif len(relative_parts) == 2:
                    language = relative_parts[0]
            elif mode == "minimalist":
                # 极简模式：所有在一层
                language = "default"
            elif mode == "custom":
                # 自定义模式：根据配置决定是否读取环境
                if self.scan_rules.get("enable_env_folder", True) and len(relative_parts) >= 3:
                    language = relative_parts[0]
                    env = relative_parts[1]
                elif len(relative_parts) >= 2:
                    language = relative_parts[0]

            # 映射语种可读名称
            lang_cn = self.lang_mapping.get(language, language)

            samples.append({
                "language": lang_cn,
                "env": env,
                "img_path": str(p.resolve()),
                "filename": p.name,
                "create_time": self._get_file_mtime(p),
                "text_source": "",
                "text_cn": "",
                "detected_lang": "",
                "is_duplicate": False
            })

        # 排序逻辑
        sort_by = self.config.get("image_processing", {}).get("sort_by", "filename")
        if sort_by == "filename":
            samples.sort(key=lambda x: self._extract_number(x["filename"]))
        else:
            samples.sort(key=lambda x: x["create_time"])

        return samples