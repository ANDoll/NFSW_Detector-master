"""CMSAEL 协调器：串联模块 A → B → C → D 的端到端管线。

调用方式：
    enhancer = CMSAELEnhancer(config)
    result = enhancer.enhance(
        visual_scores={"Smoke": 0.1, ..., "Policy": 0.05},
        video_path="test.mp4",
    )
    # result: FusionResult
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from pipeline.cmsael.text_normalizer import TextNormalizer
from pipeline.cmsael.keyword_matcher import KeywordMatcher, LABEL_KEYS
from pipeline.cmsael.fusion import CrossModalFusion, FusionResult
from pipeline.cmsael.ocr_engine import (
    OCRPipeline, OCRExtractionResult, build_default_ocr_pipeline,
)


@dataclass
class CMSAELConfig:
    """CMSAEL 配置（从 default.yaml 的 cmsael 段解析）。"""
    enabled: bool = False
    keywords_path: Optional[str] = None
    variants_path: Optional[str] = None
    ocr: dict = None
    # 复用主流程已抽帧（避免重复解码）
    reuse_main_frames: bool = True

    @classmethod
    def from_dict(cls, cfg: dict) -> "CMSAELConfig":
        cfg = cfg or {}
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            keywords_path=cfg.get("keywords_path"),
            variants_path=cfg.get("variants_path"),
            ocr=cfg.get("ocr", {}),
            reuse_main_frames=bool(cfg.get("reuse_main_frames", True)),
        )


class CMSAELEnhancer:
    """CMSAEL 端到端协调器。"""

    def __init__(self, config: CMSAELConfig):
        self.config = config
        self.text_normalizer = TextNormalizer(config.variants_path)
        self.keyword_matcher = KeywordMatcher(config.keywords_path)
        self.fusion = CrossModalFusion()
        self.ocr_pipeline: OCRPipeline = build_default_ocr_pipeline(config.ocr or {})

    @property
    def available(self) -> bool:
        """OCR 引擎是否可用。不可用时 enhance() 返回降级结果。"""
        return self.ocr_pipeline.ocr_engine.available

    def enhance(
        self,
        visual_scores: Dict[str, float],
        video_path: Optional[str] = None,
        frames: Optional[np.ndarray] = None,
        timestamps: Optional[List[float]] = None,
        fps: float = 1.0,
        duration: float = 0.0,
    ) -> FusionResult:
        """执行 CMSAEL 跨模态增强。

        Args:
            visual_scores: 现有视觉模型的七维分数（label_en -> [0,1]）
            video_path: 视频路径（与 frames 二选一）
            frames: 预抽帧数组 [N, H, W, 3] RGB
            timestamps: 每帧时间戳
            fps: 帧率
            duration: 时长

        Returns:
            FusionResult: 含增强后七维分数与完整证据链
        """
        # 补齐七维（避免 visual_scores 缺字段）
        visual_full = {k: float(visual_scores.get(k, 0.0)) for k in LABEL_KEYS}

        # 模块 A：OCR 提取
        ocr_result = self.ocr_pipeline.extract(
            video_path=video_path,
            frames=frames if self.config.reuse_main_frames and frames is not None else None,
            timestamps=timestamps,
            fps=fps,
            duration=duration,
        )

        # 模块 B：文本规范化
        # 对每个聚合后的文本片段执行规范化
        traces = []
        trace_ts = []
        trace_positions = []
        trace_flash = []
        for agg in ocr_result.aggregated:
            trace = self.text_normalizer.normalize(agg.text)
            traces.append(trace)
            trace_ts.append(agg.first_frame_t)
            # 位置取出现频次最高的
            pos = agg.positions[0] if agg.positions else "bottom"
            trace_positions.append(pos)
            trace_flash.append(agg.is_flash)

        # 模块 C：关键词匹配
        match_result = self.keyword_matcher.match(
            normalized_traces=traces,
            frame_timestamps=trace_ts,
            positions=trace_positions,
            flash_flags=trace_flash,
        )

        # 模块 D：跨模态融合
        fusion_result = self.fusion.fuse(
            visual_scores=visual_full,
            keyword_match_result=match_result,
            ocr_avg_confidence=ocr_result.avg_confidence,
            ocr_total_chars=ocr_result.total_chars,
            ocr_valid_ratio=ocr_result.valid_text_ratio,
        )

        return fusion_result

    def to_explainable_dict(self, result: FusionResult) -> dict:
        """将融合结果转为可解释 JSON 结构（供 API/报告输出）。"""
        return self.fusion.to_explainable_dict(result)
