import cv2
import re
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

class DataProcessor:
    # ISO 639-1 语言代码 → 中文名称映射表
    _LANG_MAP: Dict[str, str] = {
        "af": "南非荷兰语", "ar": "阿拉伯语", "bg": "保加利亚语",
        "bn": "孟加拉语", "ca": "加泰罗尼亚语", "cs": "捷克语",
        "cy": "威尔士语", "da": "丹麦语", "de": "德语",
        "el": "希腊语", "en": "英语", "es": "西班牙语",
        "et": "爱沙尼亚语", "fa": "波斯语", "fi": "芬兰语",
        "fr": "法语", "gu": "古吉拉特语", "he": "希伯来语",
        "hi": "印地语", "hr": "克罗地亚语", "hu": "匈牙利语",
        "id": "印尼语", "it": "意大利语", "ja": "日语",
        "kn": "卡纳达语", "ko": "韩语", "lt": "立陶宛语",
        "lv": "拉脱维亚语", "mk": "马其顿语", "ml": "马拉雅拉姆语",
        "mr": "马拉地语", "ne": "尼泊尔语", "nl": "荷兰语",
        "no": "挪威语", "pa": "旁遮普语", "pl": "波兰语",
        "pt": "葡萄牙语", "ro": "罗马尼亚语", "ru": "俄语",
        "sk": "斯洛伐克语", "sl": "斯洛文尼亚语", "so": "索马里语",
        "sq": "阿尔巴尼亚语", "sv": "瑞典语", "sw": "斯瓦希里语",
        "ta": "泰米尔语", "te": "泰卢固语", "th": "泰语",
        "tl": "他加禄语", "tr": "土耳其语", "uk": "乌克兰语",
        "ur": "乌尔都语", "vi": "越南语", "zh-cn": "中文简体",
        "zh-tw": "中文繁体",
    }

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.proc_cfg = config.get("image_processing", {})

    def image_deduplication(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """基于 pHash 算法或 MD5 进行图片精准去重"""
        if not self.proc_cfg.get("enable_deduplication", True):
            return samples

        import imagehash
        from PIL import Image

        seen_hashes = {}
        threshold = self.proc_cfg.get("hash_threshold", 4)

        for sample in samples:
            img_path = sample["img_path"]
            if not Path(img_path).exists():
                continue
            
            try:
                with Image.open(img_path) as img:
                    # 使用 pHash 感知哈希
                    img_hash = imagehash.phash(img)
                
                # 汉明距离比对
                is_dup = False
                for existing_hash, path in seen_hashes.items():
                    if img_hash - existing_hash <= threshold:
                        is_dup = True
                        break
                
                if is_dup:
                    sample["is_duplicate"] = True
                else:
                    seen_hashes[img_hash] = img_path
            except Exception as e:
                print(f"Error calculating hash for {img_path}: {e}")
                
        return samples

    @staticmethod
    def clean_text(text: str) -> str:
        """清洗 OCR 文本：去除首尾空格、多余换行、异常特殊乱码"""
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[_`]', '', text)
        return text.strip()

    @staticmethod
    def detect_language(text: str) -> Tuple[str, str]:
        """检测文本的语言。

        Args:
            text: 待检测的文本（建议至少 20 个字符以提高准确率）。

        Returns:
            (lang_code, lang_name) 元组，如 ("en", "英语")。
            若检测失败或文本太短，返回 ("unknown", "未知语言")。
        """
        if not text or len(text.strip()) < 10:
            return "unknown", "未知语言"
        try:
            from langdetect import detect_langs

            results = detect_langs(text)
            if not results:
                return "unknown", "未知语言"
            best = results[0]
            code = best.lang
            name = DataProcessor._LANG_MAP.get(code, code)
            return code, name
        except Exception:
            return "unknown", "未知语言"