"""CMSAEL 模块 C：关键词映射与标签触发层。

将规范化后的 OCR 文本与七维关键词词典匹配，输出七个维度的文本触发分数
（0-1 区间），与视频模型的七维概率向量同构，便于后续跨模态融合。

核心机制（与方案二 C.1-C.5 一致）：
- 三级权重体系：高危(0.6-1.0) / 中危(0.3-0.5) / 低危(0.1-0.2)
- 高频奖励：同词重复出现加分
- 弱触发词保护：低危词需共现或高频才计分（防误报）
- 快闪文字特殊处理：flash_text 权重 × 0.5（高危词不打折）
- 位置加权：画面边缘 × 0.8 / 中央与底部字幕条 × 1.0
- 分数硬上限 0.95，防止关键词堆砌溢出
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

from pipeline.cmsael.text_normalizer import NormalizationTrace


# 七维标签英文名（与 models.classifier.LABEL_MAP 对齐，首字母大写）
LABEL_KEYS = ["Smoke", "Blood", "Violent", "Abusive", "Sexy", "Money", "Policy"]

# 词典文件中的键（小写）
_LABEL_DICT_KEY = {
    "Smoke": "smoke",
    "Blood": "blood",
    "Violent": "violent",
    "Abusive": "abusive",
    "Sexy": "sexy",
    "Money": "money",
    "Policy": "policy",
}

LEVEL_HIGH = "high_risk"
LEVEL_MID = "mid_risk"
LEVEL_LOW = "low_risk"


@dataclass
class KeywordHit:
    """单次关键词命中记录，用于证据链。"""
    keyword: str
    label: str
    level: str
    weight: float
    matched_text: str
    frame_timestamp: float
    position: str
    is_flash: bool


@dataclass
class LabelScore:
    """单标签的文本触发分数计算详情。"""
    raw_score: float
    final_score: float
    hits: List[KeywordHit] = field(default_factory=list)
    high_freq_bonus: float = 0.0
    mid_freq_bonus: float = 0.0


@dataclass
class KeywordMatchResult:
    """关键词匹配结果，含七维分数与证据链。"""
    text_scores: Dict[str, float]            # label_en -> [0,1]
    label_details: Dict[str, LabelScore]
    all_hits: List[KeywordHit]
    low_risk_recorded: List[KeywordHit]      # 低危词命中但未计分的记录（在案不贡献）


class KeywordMatcher:
    """关键词匹配与七维分数计算。"""

    def __init__(self, keywords_config_path: Optional[str] = None):
        if keywords_config_path is None:
            keywords_config_path = os.path.join(
                os.path.dirname(__file__), "configs", "keywords.yaml"
            )
        with open(keywords_config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        # 解析为三级结构：label -> level -> [(keyword, weight)]
        self.dictionary: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
        for label_en, dict_key in _LABEL_DICT_KEY.items():
            entry = raw.get(dict_key, {}) or {}
            self.dictionary[label_en] = {
                LEVEL_HIGH: [(item["keyword"], float(item["weight"]))
                             for item in (entry.get(LEVEL_HIGH) or [])],
                LEVEL_MID: [(item["keyword"], float(item["weight"]))
                            for item in (entry.get(LEVEL_MID) or [])],
                LEVEL_LOW: [(item["keyword"], float(item["weight"]))
                            for item in (entry.get(LEVEL_LOW) or [])],
            }

        # 阈值参数（与方案二一致）
        self.score_hard_cap = 0.95
        self.high_freq_bonus = 0.1      # 高危词出现 ≥2 次额外 +0.1
        self.high_freq_threshold = 2
        self.mid_freq_bonus = 0.05      # 中危词出现 ≥3 次额外 +0.05
        self.mid_freq_threshold = 3
        self.low_risk_min_count = 3     # 低危词独立触发需出现 ≥3 次
        self.flash_text_discount = 0.5  # 快闪文字权重折扣
        self.edge_position_factor = 0.8  # 画面边缘权重

    def match(
        self,
        normalized_traces: List[NormalizationTrace],
        frame_timestamps: Optional[List[float]] = None,
        positions: Optional[List[str]] = None,
        flash_flags: Optional[List[bool]] = None,
    ) -> KeywordMatchResult:
        """对一批规范化后的文本片段执行关键词匹配。

        Args:
            normalized_traces: 每帧/每片段对应的规范化溯源
            frame_timestamps: 每条文本对应的时间戳（秒）
            positions: 每条文本在画面中的位置区域
                （top/middle/bottom/left/right/corner）
            flash_flags: 每条文本是否为快闪文字（仅出现 1-2 帧）

        Returns:
            KeywordMatchResult
        """
        n = len(normalized_traces)
        if frame_timestamps is None:
            frame_timestamps = [0.0] * n
        if positions is None:
            positions = ["bottom"] * n
        if flash_flags is None:
            flash_flags = [False] * n

        # 1. 全量扫描，收集所有命中
        all_hits: List[KeywordHit] = []
        # label -> level -> [keyword] -> list of hits（用于频次统计）
        per_label_hits: Dict[str, Dict[str, Dict[str, List[KeywordHit]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )

        for i, trace in enumerate(normalized_traces):
            text = trace.normalized
            if not text:
                continue
            ts = frame_timestamps[i] if i < len(frame_timestamps) else 0.0
            pos = positions[i] if i < len(positions) else "bottom"
            is_flash = bool(flash_flags[i]) if i < len(flash_flags) else False

            for label_en, levels in self.dictionary.items():
                for level, kw_list in levels.items():
                    for keyword, base_weight in kw_list:
                        if keyword and keyword in text:
                            hit = KeywordHit(
                                keyword=keyword,
                                label=label_en,
                                level=level,
                                weight=base_weight,
                                matched_text=text,
                                frame_timestamp=ts,
                                position=pos,
                                is_flash=is_flash,
                            )
                            all_hits.append(hit)
                            per_label_hits[label_en][level][keyword].append(hit)

        # 2. 按标签计算分数
        text_scores: Dict[str, float] = {}
        label_details: Dict[str, LabelScore] = {}
        low_risk_recorded: List[KeywordHit] = []

        for label_en in LABEL_KEYS:
            levels = per_label_hits[label_en]
            # 高危/中危词直接累加（含频次奖励与折扣）
            high_hits = [h for kw_hits in levels[LEVEL_HIGH].values() for h in kw_hits]
            mid_hits = [h for kw_hits in levels[LEVEL_MID].values() for h in kw_hits]
            low_hits = [h for kw_hits in levels[LEVEL_LOW].values() for h in kw_hits]

            # 高危词分数（快闪高危词不打折，其余快闪 × 0.5）
            high_score = 0.0
            for h in high_hits:
                w = h.weight
                if h.is_flash and h.level != LEVEL_HIGH:
                    w *= self.flash_text_discount
                elif h.is_flash:
                    pass  # 高危词快闪不打折
                # 位置加权
                w *= self._position_factor(h.position)
                high_score += w

            # 高危词高频奖励：同关键词出现 ≥2 次
            high_freq_bonus = 0.0
            for kw, hits in levels[LEVEL_HIGH].items():
                if len(hits) >= self.high_freq_threshold:
                    high_freq_bonus += self.high_freq_bonus
            high_score += high_freq_bonus

            # 中危词分数
            mid_score = 0.0
            for h in mid_hits:
                w = h.weight
                if h.is_flash:
                    w *= self.flash_text_discount
                w *= self._position_factor(h.position)
                mid_score += w

            # 中危词高频奖励：同关键词出现 ≥3 次
            mid_freq_bonus = 0.0
            for kw, hits in levels[LEVEL_MID].items():
                if len(hits) >= self.mid_freq_threshold:
                    mid_freq_bonus += self.mid_freq_bonus
            mid_score += mid_freq_bonus

            # 低危词保护机制（防误报核心）
            # 低危词仅在以下任一条件满足时才贡献分数：
            #  a) 与同一标签的高危/中危词共现于同一帧或相邻帧
            #  b) 在视频中出现 ≥3 次（不同时间点）
            #  c) 同时命中两个不同标签的低危词（联合触发）
            low_score = self._compute_low_risk_score(
                low_hits, levels[LEVEL_LOW],
                has_high_or_mid=bool(high_hits or mid_hits),
                all_low_hits=all_hits,
                current_label=label_en,
            )
            if low_score == 0.0 and low_hits:
                # 低危词命中但未达触发条件，记录在案不贡献分数
                low_risk_recorded.extend(low_hits)

            raw = high_score + mid_score + low_score
            final = min(self.score_hard_cap, raw)
            text_scores[label_en] = final
            label_details[label_en] = LabelScore(
                raw_score=raw,
                final_score=final,
                hits=high_hits + mid_hits + low_hits,
                high_freq_bonus=high_freq_bonus,
                mid_freq_bonus=mid_freq_bonus,
            )

        return KeywordMatchResult(
            text_scores=text_scores,
            label_details=label_details,
            all_hits=all_hits,
            low_risk_recorded=low_risk_recorded,
        )

    def _position_factor(self, position: str) -> float:
        """位置加权：画面边缘 × 0.8，中央与底部字幕条 × 1.0。"""
        if position in ("left", "right", "corner"):
            return self.edge_position_factor
        # top/middle/bottom 均按 1.0
        return 1.0

    def _compute_low_risk_score(
        self,
        low_hits: List[KeywordHit],
        low_levels: Dict[str, List[KeywordHit]],
        has_high_or_mid: bool,
        all_low_hits: List[KeywordHit],
        current_label: str,
    ) -> float:
        """低危词保护机制：仅在共现/高频/联合触发时才贡献分数。"""
        if not low_hits:
            return 0.0

        # 条件 a：与同一标签的高危/中危词共现 → 直接计分
        if has_high_or_mid:
            score = 0.0
            for h in low_hits:
                w = h.weight
                if h.is_flash:
                    w *= self.flash_text_discount
                w *= self._position_factor(h.position)
                score += w
            return score

        # 条件 b：低危词在视频中出现 ≥3 次（不同时间点）
        # 条件 c：同时命中两个不同标签的低危词
        other_label_low_count = sum(
            1 for h in all_low_hits
            if h.level == LEVEL_LOW and h.label != current_label
        )
        if other_label_low_count > 0:
            # 联合触发：当前标签低危词 + 其他标签低危词同时存在
            score = 0.0
            for h in low_hits:
                w = h.weight
                if h.is_flash:
                    w *= self.flash_text_discount
                w *= self._position_factor(h.position)
                score += w
            return score

        # 条件 b：同关键词出现 ≥3 次（不同时间点）
        score = 0.0
        for kw, hits in low_levels.items():
            distinct_ts = {h.frame_timestamp for h in hits}
            if len(distinct_ts) >= self.low_risk_min_count:
                for h in hits:
                    w = h.weight
                    if h.is_flash:
                        w *= self.flash_text_discount
                    w *= self._position_factor(h.position)
                    score += w
        return score

    def get_empty_scores(self) -> Dict[str, float]:
        """返回全零的七维分数（OCR 无文本时使用）。"""
        return {label: 0.0 for label in LABEL_KEYS}
