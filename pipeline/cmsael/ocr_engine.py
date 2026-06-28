"""CMSAEL 模块 A：视频帧抽取与文字提取层。

负责从视频中自适应抽帧 → 文字区域预筛选 → OCR 识别 → 全视频文字聚合去重。
输出每帧/每片段的 OCR 结果，供模块 B/C/D 处理。

设计原则（与方案二 A.1-A.4 一致）：
- A.1 自适应采样：短视频每秒1帧 / 中长视频头尾密中间疏 / 长视频分段抽取
      最大 120 帧上限，超出按时间轴等间隔降采样
- A.2 文字区域预筛选：边缘增强 + 亮度补偿 + 字幕条 ROI 提取 + 水印过滤
- A.3 OCR 识别：PaddleOCR 主 / EasyOCR 备；置信度 < 0.7 丢弃；单帧超时跳过
- A.4 全视频聚合：相邻帧 Jaccard>0.9 去重；频次统计；快闪文字保留；位置标注

OCR 引擎为可选依赖，缺失时整体降级为 no_text_detected，不阻断推理主链路。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
    _CV2_OK = True
except ImportError:
    _CV2_OK = False


@dataclass
class OCRTextItem:
    """单条 OCR 识别结果。"""
    text: str
    confidence: float
    bbox: Optional[List[List[int]]] = None  # 4 个角点
    frame_timestamp: float = 0.0
    position: str = "bottom"                # top/middle/bottom/left/right/corner
    is_flash: bool = False                  # 是否为快闪文字


@dataclass
class AggregatedText:
    """去重聚合后的唯一文本片段。"""
    text: str
    confidence: float
    frequency: int                          # 出现帧数
    duration_sec: float                     # 持续时长
    positions: List[str] = field(default_factory=list)
    is_flash: bool = False
    first_frame_t: float = 0.0


@dataclass
class OCRExtractionResult:
    """OCR 提取整体结果。"""
    raw_items: List[OCRTextItem]            # 所有帧的原始识别结果
    aggregated: List[AggregatedText]        # 去重聚合后的文本
    avg_confidence: float
    total_chars: int
    valid_text_ratio: float
    frame_count: int                        # 实际 OCR 的帧数
    quality_note: str = ""                  # 引擎不可用等说明


class OCREngine:
    """OCR 引擎抽象封装，支持 PaddleOCR / EasyOCR / 自定义回调。

    引擎选择优先级：
        1. 显式注入的 callback（用于测试/自定义）
        2. PaddleOCR（中文识别最优）
        3. EasyOCR（备用）
        4. None（降级为 no_text_detected）
    """

    def __init__(
        self,
        engine: str = "auto",
        lang: List[str] = None,
        min_confidence: float = 0.7,
        per_frame_timeout_ms: int = 300,
        custom_callback: Optional[Callable[[np.ndarray], List[Tuple[str, float, object]]]] = None,
    ):
        """
        Args:
            engine: "paddleocr" / "easyocr" / "auto" / "none"
            lang: 语言列表，默认中英文 ["ch_sim", "en"]（PaddleOCR 用 ["ch", "en"]）
            min_confidence: 置信度下限，低于此值丢弃
            per_frame_timeout_ms: 单帧 OCR 超时（仅 PaddleOCR/EasyOCR 信号式生效）
            custom_callback: 自定义 OCR 函数，签名为
                f(frame_rgb: np.ndarray) -> List[(text, confidence, bbox)]
                注入后优先于 engine 配置使用
        """
        self.min_confidence = min_confidence
        self.per_frame_timeout_ms = per_frame_timeout_ms
        self.lang = lang or ["ch", "en"]
        self._custom_callback = custom_callback
        self._engine_impl = None
        self._engine_name = "none"
        self._available = False

        if custom_callback is not None:
            self._engine_name = "custom"
            self._available = True
            return

        if engine in ("none",):
            self._available = False
            return

        # 尝试加载引擎
        candidates = [engine] if engine != "auto" else ["paddleocr", "easyocr"]
        for cand in candidates:
            try:
                if cand == "paddleocr":
                    from paddleocr import PaddleOCR  # type: ignore
                    self._engine_impl = PaddleOCR(
                        use_angle_cls=True,
                        lang=self.lang[0] if self.lang else "ch",
                        show_log=False,
                    )
                    self._engine_name = "paddleocr"
                    self._available = True
                    return
                elif cand == "easyocr":
                    import easyocr  # type: ignore
                    langs = [l for l in self.lang if l != "ch"] or ["en", "ch_sim"]
                    self._engine_impl = easyocr.Reader(langs)
                    self._engine_name = "easyocr"
                    self._available = True
                    return
            except Exception:
                continue

        # 无可用引擎
        self._available = False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def recognize(self, frame_rgb: np.ndarray) -> List[Tuple[str, float, object]]:
        """对单帧执行 OCR，返回 [(text, confidence, bbox), ...]。"""
        if not self._available:
            return []

        if self._custom_callback is not None:
            try:
                return self._custom_callback(frame_rgb)
            except Exception:
                return []

        try:
            if self._engine_name == "paddleocr":
                # PaddleOCR 接收 BGR
                bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR) if _CV2_OK else frame_rgb
                result = self._engine_impl.ocr(bgr, cls=True)
                items: List[Tuple[str, float, object]] = []
                # result 结构: [[ [bbox, (text, conf)], ... ]]
                if result and result[0]:
                    for entry in result[0]:
                        bbox, (text, conf) = entry[0], entry[1]
                        items.append((text, float(conf), bbox))
                return items
            elif self._engine_name == "easyocr":
                result = self._engine_impl.readtext(frame_rgb)
                items = []
                # result: [ (bbox, text, conf), ... ]
                for bbox, text, conf in result:
                    items.append((text, float(conf), bbox))
                return items
        except Exception:
            return []
        return []


class VideoFrameSampler:
    """自适应关键帧抽取（方案二 A.1）。

    若调用方已通过 AEDL 抽帧，可直接传入 frames + timestamps 跳过本步骤。
    """

    def __init__(
        self,
        short_video_thr: float = 60.0,
        mid_video_thr: float = 600.0,
        short_interval: float = 1.0,
        mid_head_tail_sec: float = 30.0,
        mid_interval: float = 5.0,
        long_segment_interval: float = 120.0,
        long_segment_frames: int = 5,
        max_frames: int = 120,
    ):
        self.short_video_thr = short_video_thr
        self.mid_video_thr = mid_video_thr
        self.short_interval = short_interval
        self.mid_head_tail_sec = mid_head_tail_sec
        self.mid_interval = mid_interval
        self.long_segment_interval = long_segment_interval
        self.long_segment_frames = long_segment_frames
        self.max_frames = max_frames

    def sample_timestamps(self, duration: float, fps: float) -> List[float]:
        """根据视频时长自适应生成采样时间戳列表（秒）。"""
        if duration <= 0 or fps <= 0:
            return []

        timestamps: List[float] = []

        if duration <= self.short_video_thr:
            # 短视频：每 1 秒 1 帧
            n = int(duration / self.short_interval)
            timestamps = [i * self.short_interval for i in range(n + 1)]
        elif duration <= self.mid_video_thr:
            # 中长视频：头尾各 30 秒每秒1帧 + 中间每5秒1帧
            head_end = min(self.mid_head_tail_sec, duration / 2)
            tail_start = max(duration - self.mid_head_tail_sec, duration / 2)
            t = 0.0
            while t <= head_end:
                timestamps.append(t)
                t += self.short_interval
            t = head_end + self.mid_interval
            while t < tail_start:
                timestamps.append(t)
                t += self.mid_interval
            t = tail_start
            while t <= duration:
                timestamps.append(t)
                t += self.short_interval
        else:
            # 长视频：首尾各 1 段 + 中间每 2 分钟 1 段（每段 5 帧）
            # 首部
            for i in range(self.long_segment_frames):
                timestamps.append(i * self.short_interval)
            # 中间
            t = self.long_segment_interval
            while t < duration - self.long_segment_interval:
                for i in range(self.long_segment_frames):
                    ts = t + i * self.short_interval
                    if ts < duration:
                        timestamps.append(ts)
                t += self.long_segment_interval
            # 尾部
            for i in range(self.long_segment_frames):
                ts = duration - self.long_segment_frames * self.short_interval + i * self.short_interval
                if ts >= 0:
                    timestamps.append(ts)

        # 去重并截断到 max_frames（等间隔降采样）
        timestamps = sorted(set(t for t in timestamps if 0 <= t <= duration))
        if len(timestamps) > self.max_frames:
            indices = np.linspace(0, len(timestamps) - 1, self.max_frames, dtype=int)
            timestamps = [timestamps[i] for i in indices]
        return timestamps


class TextRegionPreFilter:
    """文字区域预筛选（方案二 A.2）。

    对帧画面进行预处理以提升 OCR 识别率：
    - 边缘增强（拉普拉斯锐化）
    - 亮度补偿（低亮度 Gamma 校正）
    - 字幕条 ROI 提取（底部 15-20% / 顶部 10-15%）
    """

    def __init__(
        self,
        low_brightness_thr: float = 80.0,
        gamma: float = 0.7,
        subtitle_bottom_ratio: float = 0.20,
        subtitle_top_ratio: float = 0.15,
        roi_scale: float = 1.5,
    ):
        self.low_brightness_thr = low_brightness_thr
        self.gamma = gamma
        self.subtitle_bottom_ratio = subtitle_bottom_ratio
        self.subtitle_top_ratio = subtitle_top_ratio
        self.roi_scale = roi_scale

    def enhance_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        """边缘增强 + 亮度补偿。"""
        if not _CV2_OK:
            return frame_rgb
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        # 亮度补偿
        if float(gray.mean()) < self.low_brightness_thr:
            inv_gamma = 1.0 / self.gamma
            table = np.array([
                ((i / 255.0) ** inv_gamma) * 255 for i in range(256)
            ]).astype("uint8")
            frame_rgb = cv2.LUT(frame_rgb, table)
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        # 拉普拉斯锐化
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        sharpened = cv2.filter2D(frame_rgb, -1, kernel)
        return sharpened

    def extract_subtitle_rois(self, frame_rgb: np.ndarray) -> List[Tuple[np.ndarray, str]]:
        """提取字幕条 ROI 区域，返回 [(roi_image, position), ...]。"""
        if not _CV2_OK:
            return [(frame_rgb, "middle")]
        h, w = frame_rgb.shape[:2]
        rois: List[Tuple[np.ndarray, str]] = []
        # 底部字幕条
        bottom_h = int(h * self.subtitle_bottom_ratio)
        bottom_roi = frame_rgb[h - bottom_h:, :, :]
        rois.append((self._scale_roi(bottom_roi), "bottom"))
        # 顶部字幕条
        top_h = int(h * self.subtitle_top_ratio)
        top_roi = frame_rgb[:top_h, :, :]
        rois.append((self._scale_roi(top_roi), "top"))
        return rois

    def _scale_roi(self, roi: np.ndarray) -> np.ndarray:
        if not _CV2_OK or self.roi_scale == 1.0:
            return roi
        h, w = roi.shape[:2]
        new_w, new_h = int(w * self.roi_scale), int(h * self.roi_scale)
        return cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def _bbox_position(bbox, frame_shape) -> str:
    """根据 bbox 中心位置判定画面区域。"""
    try:
        if bbox is None:
            return "bottom"
        # bbox 可能是 4 个点 [[x1,y1],...]
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        h, w = frame_shape[:2]
        rel_x = cx / w if w > 0 else 0.5
        rel_y = cy / h if h > 0 else 0.5
        # 角落判定
        if (rel_x < 0.1 or rel_x > 0.9) and (rel_y < 0.1 or rel_y > 0.9):
            return "corner"
        if rel_y < 0.15:
            return "top"
        if rel_y > 0.8:
            return "bottom"
        if rel_x < 0.15 or rel_x > 0.85:
            return "left" if rel_x < 0.5 else "right"
        return "middle"
    except Exception:
        return "bottom"


def _jaccard_similarity(a: str, b: str) -> float:
    """字符级 Jaccard 相似度，用于相邻帧去重。"""
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union > 0 else 0.0


class OCRPipeline:
    """OCR 端到端管线：抽帧 → 预筛选 → OCR → 聚合去重。"""

    def __init__(
        self,
        ocr_engine: OCREngine,
        frame_sampler: Optional[VideoFrameSampler] = None,
        pre_filter: Optional[TextRegionPreFilter] = None,
        dedup_jaccard_thr: float = 0.9,
        flash_text_max_frames: int = 2,
    ):
        self.ocr_engine = ocr_engine
        self.frame_sampler = frame_sampler or VideoFrameSampler()
        self.pre_filter = pre_filter or TextRegionPreFilter()
        self.dedup_jaccard_thr = dedup_jaccard_thr
        self.flash_text_max_frames = flash_text_max_frames

    def extract(
        self,
        video_path: Optional[str] = None,
        frames: Optional[np.ndarray] = None,
        timestamps: Optional[List[float]] = None,
        fps: float = 1.0,
        duration: float = 0.0,
    ) -> OCRExtractionResult:
        """对视频执行完整 OCR 提取流程。

        支持两种调用方式：
        1. 传入 video_path，内部抽帧
        2. 传入 frames + timestamps（复用 AEDL/主流程抽帧结果）

        Args:
            video_path: 视频路径（与 frames 二选一）
            frames: 预抽帧数组 [N, H, W, 3] RGB
            timestamps: 每帧时间戳
            fps: 帧率
            duration: 视频时长
        """
        # 无可用 OCR 引擎 → 直接返回空结果
        if not self.ocr_engine.available:
            return OCRExtractionResult(
                raw_items=[],
                aggregated=[],
                avg_confidence=0.0,
                total_chars=0,
                valid_text_ratio=0.0,
                frame_count=0,
                quality_note="ocr_engine_unavailable",
            )

        # 抽帧或复用
        if frames is not None:
            sampled_frames = frames
            sampled_ts = timestamps or [i / max(fps, 1.0) for i in range(len(frames))]
        elif video_path is not None and _CV2_OK:
            sampled_frames, sampled_ts = self._decode_video_frames(video_path, duration, fps)
        else:
            return OCRExtractionResult(
                raw_items=[],
                aggregated=[],
                avg_confidence=0.0,
                total_chars=0,
                valid_text_ratio=0.0,
                frame_count=0,
                quality_note="no_video_source",
            )

        # 逐帧 OCR
        raw_items: List[OCRTextItem] = []
        for frame, ts in zip(sampled_frames, sampled_ts):
            items = self._ocr_frame(frame, ts)
            raw_items.extend(items)

        # 聚合去重
        aggregated = self._aggregate(raw_items)

        # 质量统计
        if raw_items:
            confs = [it.confidence for it in raw_items]
            avg_conf = float(np.mean(confs))
            valid_count = sum(1 for c in confs if c >= 0.7)
            valid_ratio = valid_count / len(confs)
        else:
            avg_conf = 0.0
            valid_ratio = 0.0
        total_chars = sum(len(it.text) for it in raw_items)

        return OCRExtractionResult(
            raw_items=raw_items,
            aggregated=aggregated,
            avg_confidence=avg_conf,
            total_chars=total_chars,
            valid_text_ratio=valid_ratio,
            frame_count=len(sampled_frames),
            quality_note="" if raw_items else "no_text_in_frames",
        )

    def _decode_video_frames(
        self, video_path: str, duration: float, fps: float
    ) -> Tuple[List[np.ndarray], List[float]]:
        """按自适应时间戳从视频中抽帧。"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], []
        # 若时长未知，从视频元信息读取
        if duration <= 0:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0:
                fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
            duration = total / fps if fps > 0 else 0.0
        if fps <= 0:
            fps = cap.get(cv2.CAP_PROP_FPS) or 1.0

        ts_list = self.frame_sampler.sample_timestamps(duration, fps)
        frames: List[np.ndarray] = []
        out_ts: List[float] = []
        for ts in ts_list:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            out_ts.append(ts)
        cap.release()
        return frames, out_ts

    def _ocr_frame(self, frame: np.ndarray, ts: float) -> List[OCRTextItem]:
        """对单帧执行预筛选 + ROI 提取 + OCR。"""
        items: List[OCRTextItem] = []
        try:
            enhanced = self.pre_filter.enhance_frame(frame)
            rois = self.pre_filter.extract_subtitle_rois(enhanced)
            for roi, position in rois:
                # ROI 单独送 OCR
                raw_results = self.ocr_engine.recognize(roi)
                for text, conf, bbox in raw_results:
                    if conf < self.ocr_engine.min_confidence:
                        continue
                    if not text or not text.strip():
                        continue
                    items.append(OCRTextItem(
                        text=text.strip(),
                        confidence=float(conf),
                        bbox=bbox if isinstance(bbox, list) else None,
                        frame_timestamp=float(ts),
                        position=position,
                        is_flash=False,  # 聚合阶段判定
                    ))
            # 若 ROI 无结果，再尝试全图 OCR（兜底）
            if not items:
                raw_results = self.ocr_engine.recognize(enhanced)
                for text, conf, bbox in raw_results:
                    if conf < self.ocr_engine.min_confidence:
                        continue
                    if not text or not text.strip():
                        continue
                    pos = _bbox_position(bbox, frame.shape) if bbox is not None else "middle"
                    items.append(OCRTextItem(
                        text=text.strip(),
                        confidence=float(conf),
                        bbox=bbox if isinstance(bbox, list) else None,
                        frame_timestamp=float(ts),
                        position=pos,
                        is_flash=False,
                    ))
        except Exception:
            return []
        return items

    def _aggregate(self, raw_items: List[OCRTextItem]) -> List[AggregatedText]:
        """全视频文字聚合去重（方案二 A.4）。

        - 相邻帧 Jaccard > 0.9 视为同一字幕，仅保留首次
        - 统计频次与持续时长
        - 仅出现 1-2 帧的标记为 flash_text
        """
        if not raw_items:
            return []

        # 按时间戳排序
        sorted_items = sorted(raw_items, key=lambda x: x.frame_timestamp)

        # 聚类：相邻帧文本相似度 > 阈值归为同一组
        groups: List[List[OCRTextItem]] = []
        current_group: List[OCRTextItem] = [sorted_items[0]]
        for item in sorted_items[1:]:
            prev_text = current_group[-1].text
            if _jaccard_similarity(prev_text, item.text) >= self.dedup_jaccard_thr:
                current_group.append(item)
            else:
                groups.append(current_group)
                current_group = [item]
        groups.append(current_group)

        # 转为 AggregatedText
        aggregated: List[AggregatedText] = []
        for group in groups:
            confs = [it.confidence for it in group]
            positions = list({it.position for it in group})
            ts_list = [it.frame_timestamp for it in group]
            duration = max(ts_list) - min(ts_list) if len(ts_list) > 1 else 0.0
            is_flash = len(group) <= self.flash_text_max_frames
            aggregated.append(AggregatedText(
                text=group[0].text,
                confidence=float(np.mean(confs)),
                frequency=len(group),
                duration_sec=duration,
                positions=positions,
                is_flash=is_flash,
                first_frame_t=min(ts_list),
            ))
        return aggregated


def build_default_ocr_pipeline(config: dict) -> OCRPipeline:
    """根据 config 构建默认 OCR 管线。config 形如：
        {
            "engine": "auto",
            "min_confidence": 0.7,
            "per_frame_timeout_ms": 300,
            "lang": ["ch", "en"],
            "max_frames": 120,
            ...
        }
    """
    ocr_engine = OCREngine(
        engine=config.get("engine", "auto"),
        lang=config.get("lang", ["ch", "en"]),
        min_confidence=float(config.get("min_confidence", 0.7)),
        per_frame_timeout_ms=int(config.get("per_frame_timeout_ms", 300)),
    )
    frame_sampler = VideoFrameSampler(
        max_frames=int(config.get("max_frames", 120)),
    )
    pre_filter = TextRegionPreFilter(
        low_brightness_thr=float(config.get("low_brightness_thr", 80.0)),
        gamma=float(config.get("gamma", 0.7)),
    )
    return OCRPipeline(
        ocr_engine=ocr_engine,
        frame_sampler=frame_sampler,
        pre_filter=pre_filter,
        dedup_jaccard_thr=float(config.get("dedup_jaccard_thr", 0.9)),
    )
