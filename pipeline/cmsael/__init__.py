"""CMSAEL 跨模态字幕审核增强层（Cross-Modal Subtitle Audit Enhancement Layer）。

通过引入 OCR 作为第二模态感知器，在不改动现有视觉模型权重、不引入文本训练数据
的前提下，对画面叠加字幕、悬浮文字、片尾引导语等文本载体进行审核，填补现有
系统对"画面正常、文字违规"型样本的漏检盲区。

四个子模块：
    A. ocr_engine      - 视频帧抽取与 OCR 文字提取
    B. text_normalizer - 文本规范化与变体还原
    C. keyword_matcher - 关键词映射与标签触发
    D. fusion          - 跨模态融合与决策

入口：CMSAELEnhancer.enhance(visual_scores, video_path_or_frames) -> FusionResult
"""
from pipeline.cmsael.text_normalizer import TextNormalizer, NormalizationTrace
from pipeline.cmsael.keyword_matcher import (
    KeywordMatcher, KeywordMatchResult, KeywordHit, LABEL_KEYS,
)
from pipeline.cmsael.fusion import (
    CrossModalFusion, FusionResult, OCRQualityInfo, LabelFusionDetail,
    SpecialRuleTriggered,
)
from pipeline.cmsael.ocr_engine import (
    OCREngine, OCRPipeline, VideoFrameSampler, TextRegionPreFilter,
    OCRExtractionResult, OCRTextItem, AggregatedText,
    build_default_ocr_pipeline,
)
from pipeline.cmsael.coordinator import CMSAELEnhancer, CMSAELConfig

__all__ = [
    "TextNormalizer", "NormalizationTrace",
    "KeywordMatcher", "KeywordMatchResult", "KeywordHit", "LABEL_KEYS",
    "CrossModalFusion", "FusionResult", "OCRQualityInfo",
    "LabelFusionDetail", "SpecialRuleTriggered",
    "OCREngine", "OCRPipeline", "VideoFrameSampler", "TextRegionPreFilter",
    "OCRExtractionResult", "OCRTextItem", "AggregatedText",
    "build_default_ocr_pipeline",
    "CMSAELEnhancer", "CMSAELConfig",
]
