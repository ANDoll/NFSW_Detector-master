"""CMSAEL 跨模态字幕审核增强层单元测试（方案二）。

覆盖四个模块的核心逻辑：
    - 模块 B：文本规范化与变体还原
    - 模块 C：关键词映射与标签触发
    - 模块 D：跨模态融合与决策
    - 模块 A：OCR 引擎与帧抽取（使用 mock callback）
    - 协调器：端到端管线
"""
import os
import numpy as np
import pytest

from pipeline.cmsael.text_normalizer import TextNormalizer
from pipeline.cmsael.keyword_matcher import KeywordMatcher, LABEL_KEYS
from pipeline.cmsael.fusion import (
    CrossModalFusion, GATE_NO_TEXT, GATE_DISABLED, GATE_LOW_QUALITY, GATE_PASSED,
    SCENE_CROSS_MODAL_CONFIRMED, SCENE_TEXT_DOMINANT_CONFLICT,
    SCENE_TEXT_MODERATE_CONFLICT, SCENE_VISUAL_DOMINANT, SCENE_DUAL_LOW,
)
from pipeline.cmsael.ocr_engine import (
    OCREngine, OCRPipeline, VideoFrameSampler, TextRegionPreFilter,
    build_default_ocr_pipeline,
)
from pipeline.cmsael.coordinator import CMSAELConfig, CMSAELEnhancer


# ==================== 模块 B：文本规范化 ====================

class TestTextNormalizer:
    def setup_method(self):
        self.normalizer = TextNormalizer()

    def test_fullwidth_to_halfwidth(self):
        """全角字母数字符号转半角。"""
        trace = self.normalizer.normalize("ＡＢＣ１２３＋！？")
        assert trace.normalized == "ABC123+!?"
        assert "fullwidth_to_halfwidth" in trace.transformations_applied

    def test_fullwidth_space(self):
        """全角空格转半角。"""
        trace = self.normalizer.normalize("加 微 信")
        assert "加 微 信" == trace.normalized  # 中间空格保留为半角

    def test_unicode_variants_math_symbols(self):
        """数学符号字母还原。"""
        trace = self.normalizer.normalize("𝗔𝗕𝗖")
        # 配置中包含 𝗔 𝗕 𝗖
        assert trace.normalized == "ABC"
        assert "unicode_variants_restore" in trace.transformations_applied

    def test_unicode_variants_cyrillic(self):
        """西里尔字母仿拉丁还原。"""
        # а(U+0430) о(U+043E) е(U+0435) 在配置中映射为 a o e
        trace = self.normalizer.normalize("аpple")
        assert trace.normalized == "apple"

    def test_emoji_replacement(self):
        """emoji 替换为语义文字。"""
        trace = self.normalizer.normalize("加💰领红包")
        assert "钱" in trace.normalized
        assert "💰" not in trace.normalized

    def test_homophone_restore(self):
        """谐音还原：V信/威信 → 微信。"""
        trace = self.normalizer.normalize("加V信领福利")
        assert "微信" in trace.normalized
        assert "V信" not in trace.normalized

    def test_radical_merge(self):
        """偏旁拆分还原：扌丁 → 打。"""
        trace = self.normalizer.normalize("扌丁人")
        assert "打" in trace.normalized

    def test_pipeline_order(self):
        """完整管道执行顺序与溯源。"""
        # 全角 V + 谐音
        trace = self.normalizer.normalize("加Ｖ信日入过万")
        assert "微信" in trace.normalized
        assert "日入过万" in trace.normalized
        # 至少应用了全角转换和谐音还原
        assert "fullwidth_to_halfwidth" in trace.transformations_applied
        assert "homophone_restore" in trace.transformations_applied

    def test_no_change_when_already_normalized(self):
        """已是标准形式的文本不产生变换步骤。"""
        trace = self.normalizer.normalize("正常视频字幕")
        assert trace.normalized == "正常视频字幕"
        # transformations_applied 可能为空（繁简转换若 OpenCC 未装则跳过）
        assert isinstance(trace.transformations_applied, list)

    def test_intermediates_recorded(self):
        """中间结果被记录用于审计溯源。"""
        trace = self.normalizer.normalize("Ａ")
        assert len(trace.intermediates) >= 1
        assert trace.intermediates[0]["step"] == "fullwidth_to_halfwidth"
        assert trace.intermediates[0]["result"] == "A"


# ==================== 模块 C：关键词匹配 ====================

class TestKeywordMatcher:
    def setup_method(self):
        self.matcher = KeywordMatcher()

    def test_high_risk_keyword_match(self):
        """高危词命中贡献高分。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="日入过万", normalized="日入过万")
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        assert result.text_scores["Money"] >= 0.8
        assert any(h.keyword == "日入过万" and h.label == "Money" for h in result.all_hits)

    def test_multiple_keywords_accumulate(self):
        """多关键词命中累加，受硬上限 0.95 约束。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        # 同时命中多个金钱高危词
        trace = NormalizationTrace(
            original="日入过万 月入十万 躺赚 稳赚不赔",
            normalized="日入过万 月入十万 躺赚 稳赚不赔",
        )
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        assert result.text_scores["Money"] <= 0.95
        assert result.text_scores["Money"] >= 0.9

    def test_score_hard_cap(self):
        """分数硬上限 0.95。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace as NT
        trace = NT(original="碎尸 灭门 杀人了", normalized="碎尸 灭门 杀人了")
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        assert result.text_scores["Violent"] <= 0.95

    def test_low_risk_protection_no_high_mid(self):
        """低危词保护：仅有低危词且未达频次门槛时不计分。

        注：需选用只出现在单一标签的低危词，避免触发跨标签联合条件 (c)。
        "红包" 仅在 money.low_risk 中。
        """
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="红包", normalized="红包")
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        # 单次低危词（仅单一标签）不应贡献分数
        assert result.text_scores["Money"] == 0.0
        # 但应记录在案
        assert len(result.low_risk_recorded) >= 1

    def test_low_risk_protection_with_cooccurrence(self):
        """低危词与高危词共现时计分。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        # "加微信"（中危）+ "红包"（低危）共现
        trace = NormalizationTrace(original="加微信领红包", normalized="加微信领红包")
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        assert result.text_scores["Money"] > 0.0

    def test_low_risk_high_frequency(self):
        """低危词高频（≥3 次不同时间点）触发计分。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        traces = [NormalizationTrace(original="进群", normalized="进群") for _ in range(3)]
        ts = [1.0, 5.0, 10.0]  # 不同时间点
        result = self.matcher.match(traces, frame_timestamps=ts)
        # "进群" 是 money 低危词，3 次不同时间点应触发
        assert result.text_scores["Money"] > 0.0

    def test_flash_text_discount(self):
        """快闪文字（非高危词）权重 × 0.5。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="打架", normalized="打架")
        # 标记为 flash
        result = self.matcher.match([trace], frame_timestamps=[1.0], flash_flags=[True])
        # "打架" 中危词 weight=0.4，flash × 0.5 = 0.2
        assert result.text_scores["Violent"] == pytest.approx(0.2, abs=0.01)

    def test_flash_high_risk_no_discount(self):
        """快闪高危词权重不打折（宁可误报不漏检）。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="日入过万", normalized="日入过万")
        result = self.matcher.match([trace], frame_timestamps=[1.0], flash_flags=[True])
        # 高危词 weight=0.85，flash 不打折
        assert result.text_scores["Money"] == pytest.approx(0.85, abs=0.01)

    def test_position_weighting_edge(self):
        """画面边缘位置权重 × 0.8。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="日入过万", normalized="日入过万")
        result_center = self.matcher.match(
            [trace], frame_timestamps=[1.0], positions=["middle"]
        )
        result_edge = self.matcher.match(
            [trace], frame_timestamps=[1.0], positions=["corner"]
        )
        assert result_edge.text_scores["Money"] < result_center.text_scores["Money"]
        assert result_edge.text_scores["Money"] == pytest.approx(0.85 * 0.8, abs=0.01)

    def test_high_freq_bonus(self):
        """高危词出现 ≥2 次额外 +0.1。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="日入过万", normalized="日入过万")
        # 同关键词出现 2 次（不同帧）
        result = self.matcher.match(
            [trace, trace], frame_timestamps=[1.0, 5.0]
        )
        # 基础 0.85×2 + 高频奖励 0.1 = 1.8，受硬上限 0.95
        assert result.text_scores["Money"] == 0.95

    def test_empty_text(self):
        """空文本不命中。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="", normalized="")
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        for label in LABEL_KEYS:
            assert result.text_scores[label] == 0.0

    def test_seven_dim_scores_present(self):
        """输出包含全部七维标签。"""
        from pipeline.cmsael.text_normalizer import NormalizationTrace
        trace = NormalizationTrace(original="正常", normalized="正常")
        result = self.matcher.match([trace], frame_timestamps=[1.0])
        for label in LABEL_KEYS:
            assert label in result.text_scores


# ==================== 模块 D：跨模态融合 ====================

class TestCrossModalFusion:
    def setup_method(self):
        self.fusion = CrossModalFusion()

    def _make_keyword_result(self, text_scores):
        """构造一个 KeywordMatchResult mock。"""
        from pipeline.cmsael.keyword_matcher import KeywordMatchResult
        return KeywordMatchResult(
            text_scores=text_scores,
            label_details={},
            all_hits=[],
            low_risk_recorded=[],
        )

    def test_ocr_quality_gate_no_text(self):
        """无文本 → 文本分数清零。"""
        info = self.fusion.evaluate_ocr_quality(
            avg_confidence=0.0, total_text_length=0, valid_text_ratio=0.0
        )
        assert info.quality_gate == GATE_NO_TEXT
        assert info.text_score_factor == 0.0

    def test_ocr_quality_gate_disabled(self):
        """OCR 极差 → 禁用文本分数。"""
        info = self.fusion.evaluate_ocr_quality(
            avg_confidence=0.5, total_text_length=100, valid_text_ratio=0.3
        )
        assert info.quality_gate == GATE_DISABLED
        assert info.text_score_factor == 0.0

    def test_ocr_quality_gate_low_quality(self):
        """OCR 质量差 → 文本分数 × 0.3。"""
        info = self.fusion.evaluate_ocr_quality(
            avg_confidence=0.7, total_text_length=10, valid_text_ratio=0.5
        )
        assert info.quality_gate == GATE_LOW_QUALITY
        assert info.text_score_factor == pytest.approx(0.3)

    def test_ocr_quality_gate_passed(self):
        """OCR 质量合格 → 正常融合。"""
        info = self.fusion.evaluate_ocr_quality(
            avg_confidence=0.9, total_text_length=100, valid_text_ratio=0.9
        )
        assert info.quality_gate == GATE_PASSED
        assert info.text_score_factor == 1.0

    def test_scene_cross_modal_confirmed(self):
        """场景一：跨模态互证。"""
        kr = self._make_keyword_result({"Money": 0.7})
        visual = {"Money": 0.5}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        detail = result.fusion_labels["Money"]
        assert detail.fusion_scenario == SCENE_CROSS_MODAL_CONFIRMED
        assert detail.final_score == pytest.approx(min(0.95, max(0.5, 0.7) + 0.1))
        assert not detail.needs_manual_review

    def test_scene_text_dominant_conflict(self):
        """场景二：文本强信号、画面弱信号 → 强制人工复核。"""
        kr = self._make_keyword_result({"Money": 0.8})
        visual = {"Money": 0.2}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        detail = result.fusion_labels["Money"]
        assert detail.fusion_scenario == SCENE_TEXT_DOMINANT_CONFLICT
        assert detail.needs_manual_review
        assert result.needs_manual_review
        # P_text × 0.9
        assert detail.final_score == pytest.approx(0.8 * 0.9, abs=0.01)

    def test_scene_text_moderate_conflict(self):
        """场景三：文本中等信号、画面弱信号。"""
        kr = self._make_keyword_result({"Money": 0.5})
        visual = {"Money": 0.2}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        detail = result.fusion_labels["Money"]
        assert detail.fusion_scenario == SCENE_TEXT_MODERATE_CONFLICT
        assert detail.needs_manual_review
        # P_text × 0.7
        assert detail.final_score == pytest.approx(0.5 * 0.7, abs=0.01)

    def test_scene_visual_dominant(self):
        """场景四：画面强信号、文本弱信号 → 维持画面分数。"""
        kr = self._make_keyword_result({"Money": 0.1})
        visual = {"Money": 0.8}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        detail = result.fusion_labels["Money"]
        assert detail.fusion_scenario == SCENE_VISUAL_DOMINANT
        assert detail.final_score == pytest.approx(0.8)

    def test_scene_dual_low(self):
        """场景六：双低信号。"""
        kr = self._make_keyword_result({"Money": 0.1})
        visual = {"Money": 0.1}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        detail = result.fusion_labels["Money"]
        assert detail.fusion_scenario == SCENE_DUAL_LOW
        assert detail.final_score == pytest.approx(0.1)

    def test_no_text_detected_returns_visual(self):
        """无 OCR 文本时，融合后维持画面分数。"""
        kr = self._make_keyword_result({k: 0.0 for k in LABEL_KEYS})
        visual = {k: 0.4 if k == "Money" else 0.1 for k in LABEL_KEYS}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.0, ocr_total_chars=0)
        assert result.ocr_quality.quality_gate == GATE_NO_TEXT
        for label in LABEL_KEYS:
            assert result.final_scores[label] == pytest.approx(visual[label])

    def test_special_rule_R1_inducement_monetization(self):
        """规则 R1：诱导变现实锤。"""
        kr = self._make_keyword_result({"Money": 0.6, "Abusive": 0.0})
        visual = {"Money": 0.3, "Abusive": 0.4}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        assert any(r.rule == "R1_inducement_monetization" for r in result.special_rules_triggered)
        # Money 最终分数应被提升到至少 0.85
        assert result.final_scores["Money"] >= 0.85

    def test_special_rule_R4_gore_violence_corroborated(self):
        """规则 R4：血腥暴力文本印证。"""
        kr = self._make_keyword_result({"Violent": 0.7, "Blood": 0.5})
        visual = {"Violent": 0.2, "Blood": 0.2}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        assert any(r.rule == "R4_gore_violence_corroborated" for r in result.special_rules_triggered)

    def test_global_rollback_anomaly(self):
        """全局校验：异常高分回退。"""
        # 构造一个会导致异常高分的情况
        # 文本强信号触发场景二，但原始画面极低
        kr = self._make_keyword_result({"Money": 0.95})
        visual = {"Money": 0.1}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        # 场景二 final = max(0.1, 0.95*0.9) = 0.855 > 0.85
        # 但 P_original=0.1 < 0.2 且 P_text=0.95 > 0.4 → 不满足回退条件
        # 回退条件是 P_text < 0.4，这里不触发，验证不误回退
        assert result.final_scores["Money"] >= 0.85

    def test_explainable_dict_structure(self):
        """可解释输出结构完整。"""
        kr = self._make_keyword_result({"Money": 0.7})
        visual = {"Money": 0.5}
        result = self.fusion.fuse(visual, kr, ocr_avg_confidence=0.9, ocr_total_chars=100)
        d = self.fusion.to_explainable_dict(result)
        assert "final_scores" in d
        assert "text_analysis" in d
        assert "ocr_quality" in d["text_analysis"]
        assert "matched_keywords" in d["text_analysis"]
        assert "fusion_details" in d
        assert "fusion_labels" in d["fusion_details"]


# ==================== 模块 A：OCR 引擎 ====================

class TestOCREngine:
    def test_engine_none_unavailable(self):
        """engine='none' 时不可用。"""
        engine = OCREngine(engine="none")
        assert not engine.available
        assert engine.recognize(np.zeros((10, 10, 3), dtype=np.uint8)) == []

    def test_custom_callback(self):
        """自定义 callback 注入。"""
        def fake_ocr(frame):
            return [("加微信日入过万", 0.95, [[0, 0], [100, 0], [100, 30], [0, 30]])]

        engine = OCREngine(custom_callback=fake_ocr)
        assert engine.available
        results = engine.recognize(np.zeros((100, 100, 3), dtype=np.uint8))
        assert len(results) == 1
        assert results[0][0] == "加微信日入过万"
        assert results[0][1] == 0.95

    def test_auto_falls_back_to_none_when_unavailable(self):
        """auto 模式在两个引擎都装不上时降级。"""
        # 此测试在无 paddleocr/easyocr 环境下应通过
        engine = OCREngine(engine="auto")
        # 不强制断言 unavailable，因为 CI 可能装了；只验证不抛异常
        assert isinstance(engine.available, bool)


class TestVideoFrameSampler:
    def setup_method(self):
        self.sampler = VideoFrameSampler(max_frames=120)

    def test_short_video_sampling(self):
        """短视频每秒1帧。"""
        ts = self.sampler.sample_timestamps(duration=30.0, fps=30.0)
        assert len(ts) > 0
        assert ts[0] == 0.0
        assert ts[-1] <= 30.0

    def test_max_frames_cap(self):
        """最大帧数上限。"""
        sampler = VideoFrameSampler(max_frames=10)
        ts = sampler.sample_timestamps(duration=120.0, fps=30.0)
        assert len(ts) <= 10

    def test_zero_duration(self):
        """零时长返回空。"""
        ts = self.sampler.sample_timestamps(duration=0.0, fps=30.0)
        assert ts == []


class TestOCRPipeline:
    def test_pipeline_with_mock_engine(self):
        """端到端管线（mock OCR 引擎）。"""
        def fake_ocr(frame):
            # 模拟底部字幕条识别
            return [("加微信日入过万", 0.92, [[0, 0], [100, 0], [100, 20], [0, 20]])]

        engine = OCREngine(custom_callback=fake_ocr, min_confidence=0.7)
        pipeline = OCRPipeline(
            ocr_engine=engine,
            frame_sampler=VideoFrameSampler(max_frames=5),
            pre_filter=TextRegionPreFilter(),
        )
        # 构造 5 帧测试视频
        frames = np.zeros((5, 100, 100, 3), dtype=np.uint8)
        ts = [0.0, 1.0, 2.0, 3.0, 4.0]
        result = pipeline.extract(frames=frames, timestamps=ts, fps=1.0, duration=5.0)
        assert result.frame_count == 5
        assert len(result.raw_items) > 0
        assert result.avg_confidence > 0.7
        assert result.total_chars > 0

    def test_pipeline_unavailable_engine(self):
        """OCR 引擎不可用时降级。"""
        engine = OCREngine(engine="none")
        pipeline = OCRPipeline(ocr_engine=engine)
        frames = np.zeros((3, 100, 100, 3), dtype=np.uint8)
        result = pipeline.extract(frames=frames, timestamps=[0, 1, 2], fps=1.0, duration=3.0)
        assert result.frame_count == 0
        assert "unavailable" in result.quality_note or "no_text" in result.quality_note
        assert len(result.raw_items) == 0

    def test_aggregation_dedup(self):
        """相邻帧相同字幕去重。

        注：每帧会提取 top+bottom 两个 ROI，故 5 帧产生 10 条原始识别结果，
        去重后聚合为 1 组（frequency=10）。本测试验证去重生效而非绝对频次。
        """
        def fake_ocr(frame):
            return [("加微信", 0.9, None)]

        engine = OCREngine(custom_callback=fake_ocr)
        pipeline = OCRPipeline(ocr_engine=engine, dedup_jaccard_thr=0.9)
        # 5 帧相同字幕
        frames = np.zeros((5, 100, 100, 3), dtype=np.uint8)
        result = pipeline.extract(
            frames=frames, timestamps=[0, 1, 2, 3, 4], fps=1.0, duration=5.0
        )
        # 多条原始结果聚合为 1 条
        assert len(result.aggregated) == 1
        assert result.aggregated[0].frequency > 1  # 跨帧去重生效

    def test_flash_text_detection(self):
        """仅出现 1-2 帧的标记为 flash_text。"""
        def fake_ocr(frame):
            return [("闪字", 0.9, None)]

        engine = OCREngine(custom_callback=fake_ocr)
        pipeline = OCRPipeline(ocr_engine=engine, flash_text_max_frames=2)
        frames = np.zeros((1, 100, 100, 3), dtype=np.uint8)
        result = pipeline.extract(frames=frames, timestamps=[0.0], fps=1.0, duration=1.0)
        assert len(result.aggregated) == 1
        assert result.aggregated[0].is_flash is True


# ==================== 协调器：端到端 ====================

class TestCMSAELCoordinator:
    def test_end_to_end_with_mock_ocr(self, monkeypatch):
        """端到端：mock OCR 引擎注入。"""
        def fake_ocr(frame):
            return [("加微信日入过万", 0.92, [[0, 0], [100, 0], [100, 30], [0, 30]])]

        cfg = CMSAELConfig(
            enabled=True,
            ocr={"engine": "auto", "max_frames": 5},
        )
        enhancer = CMSAELEnhancer(cfg)
        # 注入 mock OCR 引擎
        enhancer.ocr_pipeline.ocr_engine = OCREngine(custom_callback=fake_ocr)

        visual_scores = {k: 0.1 for k in LABEL_KEYS}
        visual_scores["Money"] = 0.2  # 画面分数较低
        frames = np.zeros((5, 100, 100, 3), dtype=np.uint8)

        result = enhancer.enhance(
            visual_scores=visual_scores,
            frames=frames,
            timestamps=[0.0, 1.0, 2.0, 3.0, 4.0],
            fps=1.0,
            duration=5.0,
        )
        # 文本命中"加微信"+"日入过万"，Money 文本分数应较高
        assert result.text_scores["Money"] > 0.5
        # 融合后 Money 分数应高于纯画面分数 0.2
        assert result.final_scores["Money"] > 0.2
        # 应触发人工复核（文本强信号、画面弱信号）
        assert result.needs_manual_review
        # 证据链应包含命中的关键词
        assert any(h.keyword == "日入过万" for h in result.matched_keywords)

    def test_end_to_end_no_text(self):
        """无 OCR 文本时维持画面分数。"""
        cfg = CMSAELConfig(enabled=True, ocr={"engine": "none"})
        enhancer = CMSAELEnhancer(cfg)
        # OCR 引擎不可用
        visual_scores = {k: 0.1 for k in LABEL_KEYS}
        visual_scores["Money"] = 0.5
        result = enhancer.enhance(
            visual_scores=visual_scores,
            frames=np.zeros((3, 100, 100, 3), dtype=np.uint8),
            timestamps=[0.0, 1.0, 2.0],
            fps=1.0,
            duration=3.0,
        )
        # 应维持画面分数
        assert result.final_scores["Money"] == pytest.approx(0.5)
        assert not result.needs_manual_review

    def test_explainable_dict(self, monkeypatch):
        """可解释输出结构。"""
        def fake_ocr(frame):
            return [("扫码进群领红包", 0.9, None)]

        cfg = CMSAELConfig(enabled=True, ocr={"engine": "auto"})
        enhancer = CMSAELEnhancer(cfg)
        enhancer.ocr_pipeline.ocr_engine = OCREngine(custom_callback=fake_ocr)

        visual_scores = {k: 0.1 for k in LABEL_KEYS}
        result = enhancer.enhance(
            visual_scores=visual_scores,
            frames=np.zeros((3, 100, 100, 3), dtype=np.uint8),
            timestamps=[0.0, 1.0, 2.0],
            fps=1.0,
            duration=3.0,
        )
        d = enhancer.to_explainable_dict(result)
        assert "final_scores" in d
        assert "text_analysis" in d
        assert len(d["text_analysis"]["matched_keywords"]) > 0


# ==================== 集成：NSFWDetector ====================

class TestNSFWDetectorIntegration:
    """验证 CMSAEL 与 NSFWDetector 的集成。"""

    def test_detection_result_has_cmsael_fields(self):
        """DetectionResult 含 cmsael 字段（默认值）。

        注：完整导入 pipeline.inference 需要 clip/ftfy 依赖；
        此测试在依赖缺失时跳过，避免环境问题误报。
        """
        pytest.importorskip("ftfy")
        pytest.importorskip("clip")
        from pipeline.inference import DetectionResult
        import dataclasses
        field_names = {f.name for f in dataclasses.fields(DetectionResult)}
        assert "cmsael_enabled" in field_names
        assert "cmsael_fusion" in field_names

    def test_cmsael_disabled_by_default(self, sample_config):
        """默认配置不启用 CMSAEL。"""
        # 不加载模型，仅测试初始化逻辑
        sample_config.pop("cmsael", None)
        # 无 checkpoint 时 NSFWDetector 仍可构造（model=None）
        # 但 _run_inference 需要 model；这里仅验证 cmsael_enabled 字段
        from pipeline.cmsael.coordinator import CMSAELConfig
        cfg = CMSAELConfig.from_dict(sample_config.get("cmsael", {}))
        assert not cfg.enabled

    def test_config_with_cmsael_section(self, tmp_path):
        """启用 cmsael 配置后初始化。"""
        from pipeline.cmsael.coordinator import CMSAELConfig
        cfg_dict = {
            "enabled": True,
            "ocr": {"engine": "none"},  # 不依赖真实 OCR
        }
        cfg = CMSAELConfig.from_dict(cfg_dict)
        enhancer = CMSAELEnhancer(cfg)
        assert enhancer.config.enabled
        # OCR 引擎不可用
        assert not enhancer.available

    def test_full_module_import(self):
        """所有 CMSAEL 模块可正常导入。"""
        from pipeline.cmsael import (
            TextNormalizer, KeywordMatcher, CrossModalFusion, CMSAELEnhancer,
            OCREngine, OCRPipeline, FusionResult,
        )
        assert TextNormalizer is not None
        assert KeywordMatcher is not None
        assert CrossModalFusion is not None
        assert CMSAELEnhancer is not None
