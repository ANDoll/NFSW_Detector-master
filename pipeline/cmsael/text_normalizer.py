"""CMSAEL 模块 B：文本规范化与变体还原层。

将 OCR 提取的文字进行六级规范化管道处理，把对抗变体还原为标准形式后再送入
关键词匹配。管道执行顺序（与方案二 B.7 一致）：

    原始文本 → 全角半角统一 → 繁简转换 → Unicode 异体字还原
            → emoji 替换 → 谐音还原 → 偏旁合并 → 规范化文本

每步保留中间结果，命中关键词时可回查是经哪一步还原后命中的（用于审计溯源）。

设计原则：
- OpenCC 与 PaddleOCR 等可选依赖缺失时优雅降级，不阻断核心流程。
- 变体映射表外部化为 variants.yaml，支持热更新，无需改代码。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml


@dataclass
class NormalizationTrace:
    """单条文本的规范化溯源记录。命中关键词时可回查还原路径。"""
    original: str
    normalized: str
    transformations_applied: List[str] = field(default_factory=list)
    intermediates: List[Dict[str, str]] = field(default_factory=list)

    def add_step(self, step_name: str, result: str) -> None:
        self.transformations_applied.append(step_name)
        self.intermediates.append({"step": step_name, "result": result})


class TextNormalizer:
    """六级文本规范化管道。线程安全（无共享可变状态）。"""

    def __init__(self, variants_config_path: Optional[str] = None):
        """加载变体映射表。

        Args:
            variants_config_path: variants.yaml 路径。None 则使用模块内置默认路径。
        """
        if variants_config_path is None:
            variants_config_path = os.path.join(
                os.path.dirname(__file__), "configs", "variants.yaml"
            )
        with open(variants_config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}

        self.unicode_variants: Dict[str, str] = self.config.get("unicode_variants", {}) or {}
        self.emoji_replacements: Dict[str, str] = self.config.get("emoji_replacements", {}) or {}
        self.homophone_replacements: Dict[str, str] = self.config.get("homophone_replacements", {}) or {}
        self.radical_merges: Dict[str, str] = self.config.get("radical_merges", {}) or {}
        self.fullwidth_enabled: bool = bool(self.config.get("fullwidth_to_halfwidth", True))
        self.t2s_enabled: bool = bool(self.config.get("traditional_to_simplified", True))

        # OpenCC 懒加载（可能未安装）
        self._t2s_converter = None
        self._opencc_checked = False

    def _get_t2s_converter(self):
        """懒加载 OpenCC 繁简转换器。未安装时返回 None。"""
        if self._opencc_checked:
            return self._t2s_converter
        self._opencc_checked = True
        if not self.t2s_enabled:
            return None
        try:
            from opencc import OpenCC  # type: ignore
            # t2s: 繁体 -> 简体
            self._t2s_converter = OpenCC("t2s")
        except Exception:
            self._t2s_converter = None
        return self._t2s_converter

    # ==================== 六级管道各步骤 ====================

    def normalize_fullwidth(self, text: str) -> str:
        """B.1 全角字母数字符号转半角（U+FF01-FF5E -> U+0021-007E）。"""
        if not self.fullwidth_enabled:
            return text
        chars = []
        for ch in text:
            code = ord(ch)
            # 全角 ASCII 范围：U+FF01..U+FF5E -> U+0021..U+007E
            if 0xFF01 <= code <= 0xFF5E:
                chars.append(chr(code - 0xFEE0))
            # 全角空格 U+3000 -> 半角空格
            elif code == 0x3000:
                chars.append(" ")
            else:
                chars.append(ch)
        return "".join(chars)

    def normalize_traditional(self, text: str) -> str:
        """B.2 繁体转简体（依赖 OpenCC，未安装则原样返回）。"""
        converter = self._get_t2s_converter()
        if converter is None:
            return text
        try:
            return converter.convert(text)
        except Exception:
            return text

    def normalize_unicode_variants(self, text: str) -> str:
        """B.3 Unicode 异体字还原（数学符号/西里尔/希腊/上下标）。"""
        if not self.unicode_variants:
            return text
        # 直接逐字符查表替换；命中率低，遍历成本可接受
        return "".join(self.unicode_variants.get(ch, ch) for ch in text)

    def normalize_emoji(self, text: str) -> str:
        """B.4 emoji/特殊符号替换为语义文字。"""
        if not self.emoji_replacements:
            return text
        result = text
        for emoji, replacement in self.emoji_replacements.items():
            if emoji in result:
                result = result.replace(emoji, replacement)
        return result

    def normalize_homophone(self, text: str) -> str:
        """B.5 谐音/拼音还原（保守策略，仅覆盖高频对抗变体）。"""
        if not self.homophone_replacements:
            return text
        result = text
        for variant, standard in self.homophone_replacements.items():
            if variant in result:
                result = result.replace(variant, standard)
        return result

    def normalize_radical(self, text: str) -> str:
        """B.6 偏旁拆分还原（相邻偏旁部首合并为合字）。"""
        if not self.radical_merges:
            return text
        result = text
        for split_form, combined in self.radical_merges.items():
            if split_form in result:
                result = result.replace(split_form, combined)
        return result

    # ==================== 主入口 ====================

    def normalize(self, text: str) -> NormalizationTrace:
        """对单条 OCR 文本执行完整六级规范化管道。

        Returns:
            NormalizationTrace: 含原始文本、最终规范化结果、各步骤溯源。
        """
        trace = NormalizationTrace(original=text, normalized=text)

        # B.1 全角半角统一
        step1 = self.normalize_fullwidth(text)
        if step1 != text:
            trace.add_step("fullwidth_to_halfwidth", step1)
        current = step1

        # B.2 繁简转换
        step2 = self.normalize_traditional(current)
        if step2 != current:
            trace.add_step("traditional_to_simplified", step2)
        current = step2

        # B.3 Unicode 异体字还原
        step3 = self.normalize_unicode_variants(current)
        if step3 != current:
            trace.add_step("unicode_variants_restore", step3)
        current = step3

        # B.4 emoji 替换
        step4 = self.normalize_emoji(current)
        if step4 != current:
            trace.add_step("emoji_replacement", step4)
        current = step4

        # B.5 谐音还原
        step5 = self.normalize_homophone(current)
        if step5 != current:
            trace.add_step("homophone_restore", step5)
        current = step5

        # B.6 偏旁合并
        step6 = self.normalize_radical(current)
        if step6 != current:
            trace.add_step("radical_merge", step6)
        current = step6

        trace.normalized = current
        return trace

    def normalize_batch(self, texts: List[str]) -> List[NormalizationTrace]:
        """批量规范化。"""
        return [self.normalize(t) for t in texts]
