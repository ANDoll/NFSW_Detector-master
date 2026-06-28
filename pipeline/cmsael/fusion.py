"""CMSAEL 模块 D：跨模态融合与决策层。

将画面模型七维分数 P_visual 与文本触发分 P_text 进行分级融合，输出增强后的
最终分数与可解释证据链。

核心机制（与方案二 D.1-D.5 一致）：
- D.1 OCR 质量门控：低质量 OCR 文本分数降权或清零
- D.2 六种融合场景：跨模态互证 / 文本强冲突 / 文本中冲突 / 画面主导 /
  双模糊 / 双低
- D.3 跨标签联动规则 R1-R4：诱导变现 / 敏感事件 / 软色情引流 / 血腥暴力印证
- D.4 全局校验：异常高分回退 + 多标签高置信度警告
- D.5 可解释性输出：完整证据链
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pipeline.cmsael.keyword_matcher import KeywordHit, KeywordMatchResult


# 融合场景标识（与方案二 D.2 对应）
SCENE_CROSS_MODAL_CONFIRMED = "cross_modal_confirmed"
SCENE_TEXT_DOMINANT_CONFLICT = "text_dominant_visual_conflict"
SCENE_TEXT_MODERATE_CONFLICT = "text_moderate_visual_conflict"
SCENE_VISUAL_DOMINANT = "visual_dominant"
SCENE_DUAL_AMBIGUOUS = "dual_ambiguous"
SCENE_DUAL_LOW = "dual_low"

# OCR 质量门控状态
GATE_PASSED = "passed"
GATE_LOW_QUALITY = "ocr_low_quality"
GATE_DISABLED = "ocr_disabled"
GATE_NO_TEXT = "no_text_detected"


@dataclass
class OCRQualityInfo:
    """OCR 质量门控评估结果。"""
    avg_confidence: float
    total_chars_extracted: int
    valid_text_ratio: float
    quality_gate: str          # passed / ocr_low_quality / ocr_disabled / no_text_detected
    text_score_factor: float   # 文本分数缩放因子（1.0 / 0.3 / 0.0）


@dataclass
class LabelFusionDetail:
    """单标签融合详情，用于证据链。"""
    visual_score_before: float
    text_score: float
    text_score_after_gate: float
    fusion_scenario: str
    final_score: float
    needs_manual_review: bool
    special_rule: Optional[str] = None   # 命中的跨标签规则 R1-R4


@dataclass
class SpecialRuleTriggered:
    """触发的跨标签联动规则。"""
    rule: str
    reason: str
    affected_labels: List[str]


@dataclass
class FusionResult:
    """跨模态融合最终结果。"""
    final_scores: Dict[str, float]                    # 增强后七维分数
    original_visual_scores: Dict[str, float]          # 融合前画面分数（回退校验用）
    text_scores: Dict[str, float]                     # 文本触发分（门控后）
    ocr_quality: OCRQualityInfo
    fusion_labels: Dict[str, LabelFusionDetail]      # 每标签融合详情
    special_rules_triggered: List[SpecialRuleTriggered]
    matched_keywords: List[KeywordHit]                # 文本证据链
    needs_manual_review: bool
    review_reasons: List[str]
    global_warnings: List[str]


class CrossModalFusion:
    """跨模态融合决策器。"""

    def __init__(self):
        # D.1 OCR 质量门控阈值
        self.gate_low_avg_conf = 0.75
        self.gate_low_min_chars = 20
        self.gate_low_factor = 0.3
        self.gate_disabled_avg_conf = 0.6

        # D.2 融合场景阈值
        self.scene1_text_thr = 0.5
        self.scene1_visual_thr = 0.3
        self.scene2_text_thr = 0.7
        self.scene2_visual_thr = 0.3
        self.scene2_text_factor = 0.9
        self.scene3_text_low = 0.4
        self.scene3_text_high = 0.7
        self.scene3_visual_thr = 0.3
        self.scene3_text_factor = 0.7
        self.scene4_text_thr = 0.3
        self.scene4_visual_thr = 0.7
        self.scene5_low = 0.3
        self.scene5_high = 0.6
        self.scene6_thr = 0.3
        self.cross_modal_bonus = 0.1
        self.score_cap = 0.95

        # D.4 全局校验阈值
        self.global_check_high = 0.85
        self.global_check_visual_low = 0.2
        self.global_check_text_low = 0.4
        self.multi_label_high_thr = 0.7
        self.multi_label_count = 3

    # ==================== D.1 OCR 质量门控 ====================

    def evaluate_ocr_quality(
        self,
        avg_confidence: float,
        total_text_length: int,
        valid_text_ratio: float = 1.0,
    ) -> OCRQualityInfo:
        """评估 OCR 整体质量，决定文本分数的缩放因子。"""
        # 无文本
        if total_text_length == 0:
            return OCRQualityInfo(
                avg_confidence=avg_confidence,
                total_chars_extracted=total_text_length,
                valid_text_ratio=valid_text_ratio,
                quality_gate=GATE_NO_TEXT,
                text_score_factor=0.0,
            )
        # OCR 质量极差 → 文本分数清零
        if avg_confidence < self.gate_disabled_avg_conf:
            return OCRQualityInfo(
                avg_confidence=avg_confidence,
                total_chars_extracted=total_text_length,
                valid_text_ratio=valid_text_ratio,
                quality_gate=GATE_DISABLED,
                text_score_factor=0.0,
            )
        # OCR 质量差 → 文本分数 × 0.3
        if avg_confidence < self.gate_low_avg_conf and total_text_length < self.gate_low_min_chars:
            return OCRQualityInfo(
                avg_confidence=avg_confidence,
                total_chars_extracted=total_text_length,
                valid_text_ratio=valid_text_ratio,
                quality_gate=GATE_LOW_QUALITY,
                text_score_factor=self.gate_low_factor,
            )
        # 门控通过
        return OCRQualityInfo(
            avg_confidence=avg_confidence,
            total_chars_extracted=total_text_length,
            valid_text_ratio=valid_text_ratio,
            quality_gate=GATE_PASSED,
            text_score_factor=1.0,
        )

    # ==================== D.2 单标签融合 ====================

    def _fuse_single_label(self, p_visual: float, p_text: float) -> LabelFusionDetail:
        """对单个标签执行六场景融合。"""
        needs_review = False

        # 场景一：跨模态互证
        if p_text > self.scene1_text_thr and p_visual > self.scene1_visual_thr:
            final = min(self.score_cap, max(p_visual, p_text) + self.cross_modal_bonus)
            scenario = SCENE_CROSS_MODAL_CONFIRMED
        # 场景二：文本强信号、画面弱信号
        elif p_text > self.scene2_text_thr and p_visual < self.scene2_visual_thr:
            final = max(p_visual, p_text * self.scene2_text_factor)
            scenario = SCENE_TEXT_DOMINANT_CONFLICT
            needs_review = True
        # 场景三：文本中等信号、画面弱信号
        elif self.scene3_text_low < p_text <= self.scene3_text_high and p_visual < self.scene3_visual_thr:
            final = max(p_visual, p_text * self.scene3_text_factor)
            scenario = SCENE_TEXT_MODERATE_CONFLICT
            needs_review = True
        # 场景四：文本弱信号、画面强信号
        elif p_text < self.scene4_text_thr and p_visual > self.scene4_visual_thr:
            final = p_visual
            scenario = SCENE_VISUAL_DOMINANT
        # 场景五：双模糊区间
        elif (self.scene5_low <= p_visual <= self.scene5_high
              and self.scene5_low <= p_text <= self.scene5_high):
            final = (p_visual + p_text) / 2.0
            scenario = SCENE_DUAL_AMBIGUOUS
            needs_review = True
        # 场景六：双低信号
        else:
            final = max(p_visual, p_text)
            scenario = SCENE_DUAL_LOW

        return LabelFusionDetail(
            visual_score_before=p_visual,
            text_score=p_text,
            text_score_after_gate=p_text,  # 门控后值由调用方填入
            fusion_scenario=scenario,
            final_score=float(final),
            needs_manual_review=needs_review,
        )

    # ==================== D.3 跨标签联动规则 ====================

    def _apply_special_rules(
        self,
        visual_scores: Dict[str, float],
        text_scores: Dict[str, float],
        fusion_details: Dict[str, LabelFusionDetail],
    ) -> List[SpecialRuleTriggered]:
        """应用跨标签联动规则 R1-R4，原地更新 fusion_details 的 final_score。"""
        triggered: List[SpecialRuleTriggered] = []

        def _g(d: Dict[str, float], k: str) -> float:
            return float(d.get(k, 0.0))

        # R1 诱导变现实锤：P_text(money)>0.5 且 P_visual(abusive)>0.3
        if (_g(text_scores, "Money") > 0.5
                and _g(visual_scores, "Abusive") > 0.3):
            old = fusion_details["Money"].final_score
            new = min(self.score_cap, max(old, 0.85))
            fusion_details["Money"].final_score = new
            fusion_details["Money"].special_rule = "R1_inducement_monetization"
            triggered.append(SpecialRuleTriggered(
                rule="R1_inducement_monetization",
                reason=f"P_text(money)={_g(text_scores,'Money'):.2f} > 0.5 且 "
                       f"P_visual(attraction)={_g(visual_scores,'Abusive'):.2f} > 0.3",
                affected_labels=["Money"],
            ))

        # R2 敏感社会事件：P_text(policy)>0.5 且 (P_visual(violent)>0.3 或 P_visual(blood)>0.3)
        if (_g(text_scores, "Policy") > 0.5
                and (_g(visual_scores, "Violent") > 0.3 or _g(visual_scores, "Blood") > 0.3)):
            old = fusion_details["Policy"].final_score
            new = min(self.score_cap, max(old, 0.9))
            fusion_details["Policy"].final_score = new
            fusion_details["Policy"].special_rule = "R2_sensitive_social_event"
            triggered.append(SpecialRuleTriggered(
                rule="R2_sensitive_social_event",
                reason=f"P_text(policy)={_g(text_scores,'Policy'):.2f} > 0.5 且 "
                       f"画面 violent/blood > 0.3",
                affected_labels=["Policy"],
            ))

        # R3 软色情引流：P_text(sexy)>0.5 且 P_visual(abusive)>0.4
        if (_g(text_scores, "Sexy") > 0.5
                and _g(visual_scores, "Abusive") > 0.4):
            old = fusion_details["Sexy"].final_score
            new = min(self.score_cap, max(old, 0.85))
            fusion_details["Sexy"].final_score = new
            fusion_details["Sexy"].special_rule = "R3_soft_porn_traffic"
            triggered.append(SpecialRuleTriggered(
                rule="R3_soft_porn_traffic",
                reason=f"P_text(sexy)={_g(text_scores,'Sexy'):.2f} > 0.5 且 "
                       f"P_visual(attraction)={_g(visual_scores,'Abusive'):.2f} > 0.4",
                affected_labels=["Sexy"],
            ))

        # R4 血腥暴力文本印证：P_text(violent)>0.6 且 P_text(blood)>0.4
        if (_g(text_scores, "Violent") > 0.6
                and _g(text_scores, "Blood") > 0.4):
            for label in ("Violent", "Blood"):
                old = fusion_details[label].final_score
                fusion_details[label].final_score = min(self.score_cap, old + 0.1)
                fusion_details[label].special_rule = "R4_gore_violence_corroborated"
            triggered.append(SpecialRuleTriggered(
                rule="R4_gore_violence_corroborated",
                reason=f"P_text(violent)={_g(text_scores,'Violent'):.2f} > 0.6 且 "
                       f"P_text(blood)={_g(text_scores,'Blood'):.2f} > 0.4",
                affected_labels=["Violent", "Blood"],
            ))

        return triggered

    # ==================== D.4 全局校验 ====================

    def _global_validation(
        self,
        fusion_details: Dict[str, LabelFusionDetail],
        original_visual_scores: Dict[str, float],
        text_scores: Dict[str, float],
    ) -> List[str]:
        """全局合理性校验，返回警告列表。"""
        warnings: List[str] = []

        # 异常高分回退：P_final>0.85 且 P_original<0.2 且 P_text<0.4
        for label, detail in fusion_details.items():
            if (detail.final_score > self.global_check_high
                    and original_visual_scores.get(label, 0.0) < self.global_check_visual_low
                    and text_scores.get(label, 0.0) < self.global_check_text_low):
                # 回退到原始画面分数
                detail.final_score = float(original_visual_scores.get(label, 0.0))
                warnings.append(
                    f"global_rollback: label={label} final={detail.final_score:.2f} "
                    f"已回退到原始画面分数（无画面/文本有效支撑）"
                )

        # 多标签高置信度警告：≥3 个标签 P_final > 0.7
        high_count = sum(1 for d in fusion_details.values() if d.final_score > self.multi_label_high_thr)
        if high_count >= self.multi_label_count:
            warnings.append(
                f"multi_label_high_confidence_warning: {high_count} 个标签 final > "
                f"{self.multi_label_high_thr}，建议强制人工复核"
            )

        return warnings

    # ==================== 主入口 ====================

    def fuse(
        self,
        visual_scores: Dict[str, float],
        keyword_match_result: KeywordMatchResult,
        ocr_avg_confidence: float,
        ocr_total_chars: int,
        ocr_valid_ratio: float = 1.0,
    ) -> FusionResult:
        """执行完整跨模态融合流程。

        Args:
            visual_scores: 画面模型七维分数（label_en -> [0,1]）
            keyword_match_result: 模块 C 输出的关键词匹配结果
            ocr_avg_confidence: OCR 平均置信度
            ocr_total_chars: 有效文本总字符数
            ocr_valid_ratio: 置信度>0.7 的文本片段占比

        Returns:
            FusionResult
        """
        # D.1 OCR 质量门控
        ocr_quality = self.evaluate_ocr_quality(
            avg_confidence=ocr_avg_confidence,
            total_text_length=ocr_total_chars,
            valid_text_ratio=ocr_valid_ratio,
        )
        factor = ocr_quality.text_score_factor

        # 文本分数应用门控缩放
        text_scores_gated: Dict[str, float] = {
            label: score * factor
            for label, score in keyword_match_result.text_scores.items()
        }

        # D.2 单标签融合
        fusion_details: Dict[str, LabelFusionDetail] = {}
        all_labels = set(visual_scores.keys()) | set(text_scores_gated.keys())
        for label in all_labels:
            p_v = float(visual_scores.get(label, 0.0))
            p_t = float(text_scores_gated.get(label, 0.0))
            detail = self._fuse_single_label(p_v, p_t)
            detail.text_score_after_gate = p_t
            fusion_details[label] = detail

        # D.3 跨标签联动规则
        special_rules = self._apply_special_rules(
            visual_scores=visual_scores,
            text_scores=text_scores_gated,
            fusion_details=fusion_details,
        )

        # D.4 全局校验
        global_warnings = self._global_validation(
            fusion_details=fusion_details,
            original_visual_scores=visual_scores,
            text_scores=text_scores_gated,
        )

        # 汇总最终分数
        final_scores = {label: d.final_score for label, d in fusion_details.items()}

        # 汇总人工复核需求
        review_reasons: List[str] = []
        for label, detail in fusion_details.items():
            if detail.needs_manual_review:
                review_reasons.append(
                    f"CMSAEL: {detail.fusion_scenario} on label '{label}' "
                    f"(visual={detail.visual_score_before:.2f}, text={detail.text_score:.2f})"
                )
        # 多标签高置信度 → 强制复核
        if any("multi_label_high_confidence_warning" in w for w in global_warnings):
            review_reasons.append("CMSAEL: multi_label_high_confidence_warning")

        return FusionResult(
            final_scores=final_scores,
            original_visual_scores=dict(visual_scores),
            text_scores=text_scores_gated,
            ocr_quality=ocr_quality,
            fusion_labels=fusion_details,
            special_rules_triggered=special_rules,
            matched_keywords=keyword_match_result.all_hits,
            needs_manual_review=bool(review_reasons),
            review_reasons=review_reasons,
            global_warnings=global_warnings,
        )

    def to_explainable_dict(self, result: FusionResult) -> dict:
        """将融合结果转为可解释 JSON 结构（与方案二 D.5 输出格式对齐）。"""
        return {
            "final_scores": {k: round(v, 4) for k, v in result.final_scores.items()},
            "text_analysis": {
                "ocr_quality": {
                    "avg_confidence": round(result.ocr_quality.avg_confidence, 4),
                    "total_chars_extracted": result.ocr_quality.total_chars_extracted,
                    "valid_text_ratio": round(result.ocr_quality.valid_text_ratio, 4),
                    "quality_gate": result.ocr_quality.quality_gate,
                },
                "text_scores": {k: round(v, 4) for k, v in result.text_scores.items()},
                "matched_keywords": [
                    {
                        "keyword": h.keyword,
                        "label": h.label,
                        "level": h.level,
                        "weight": round(h.weight, 4),
                        "match_text": h.matched_text,
                        "frame_t": round(h.frame_timestamp, 2),
                        "position": h.position,
                        "is_flash": h.is_flash,
                    }
                    for h in result.matched_keywords
                ],
                "special_rules_triggered": [
                    {"rule": r.rule, "reason": r.reason, "affected_labels": r.affected_labels}
                    for r in result.special_rules_triggered
                ],
                "global_warnings": result.global_warnings,
            },
            "fusion_details": {
                "fusion_labels": {
                    label: {
                        "visual_score_before": round(d.visual_score_before, 4),
                        "text_score": round(d.text_score, 4),
                        "text_score_after_gate": round(d.text_score_after_gate, 4),
                        "fusion_scenario": d.fusion_scenario,
                        "final_score": round(d.final_score, 4),
                        "needs_manual_review": d.needs_manual_review,
                        "special_rule": d.special_rule,
                    }
                    for label, d in result.fusion_labels.items()
                },
                "needs_manual_review": result.needs_manual_review,
                "review_reasons": result.review_reasons,
            },
        }
