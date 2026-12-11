"""一次完整分析：关键点序列 → 预处理 → 分期 → 指标 → 评分 → 诊断报告。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from peskill.analysis.kinematics import Kinematics
from peskill.analysis.metrics import CONTACT_INSTANT, METRIC_JOINTS, TIME_BASED, Context, Measurement, measure_all
from peskill.analysis.phases import PHASE_NAMES, Phases, detect_phases
from peskill.analysis.preprocess import clean
from peskill.analysis.quality import QualityItem, check_footage, no_stroke_item
from peskill.analysis.scoring import ScoreCard, score
from peskill.analysis.segmentation import Detection, StrokeSegment, find_strokes
from peskill.analysis.standards import Standard, load_standard
from peskill.core.pose import PoseSequence

LOW_CONFIDENCE = 0.6      # 低于该值的指标在报告中标注“可信度较低”
MIN_CONFIDENCE = 0.25     # 低于该值的指标不评分

# 优先用身后机位测量的指标
PREFER_BACK = {"trunk_turn"}


@dataclass
class Analysis:
    standard: Standard
    seq: PoseSequence            # 预处理后（右手化）的侧面序列
    kin: Kinematics
    phases: Phases
    measurements: dict[str, Measurement]
    card: ScoreCard
    back_seq: PoseSequence | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        fps = self.seq.fps
        ph = self.phases
        return {
            "stroke": self.standard.stroke,
            "stroke_name": self.standard.name,
            "standard_version": self.standard.version,
            "standard_status": self.standard.status,
            "fps": fps,
            "n_frames": self.seq.n_frames,
            "handedness_original": self.meta.get("handedness", "right"),
            "phases": {name: {"name": PHASE_NAMES[name], "start_frame": a, "end_frame": b,
                              "start_s": round(a / fps, 3), "end_s": round(b / fps, 3)}
                       for name, (a, b) in ph.ranges().items()},
            "contact_frame": ph.contact,
            "total": _r(self.card.total),
            "coverage": round(self.card.coverage, 3),
            "phase_scores": {p: _r(100 * s) for p, s in self.card.phase_scores.items()},
            "indicators": [{
                "id": r.id, "name": r.name, "phase": r.phase, "phase_name": PHASE_NAMES.get(r.phase, r.phase),
                "unit": r.unit, "value": _r(r.value, 3), "range": list(r.range), "score": _r(r.score, 3),
                "weight": r.weight, "status": r.status, "evidence_frame": r.frame, "note": r.note,
                "error": r.error, "confidence": round(r.confidence, 2),
                "low_confidence": r.available and r.confidence < LOW_CONFIDENCE,
            } for r in self.card.indicators],
            "issues": [{"id": r.id, "name": r.error["name"] if r.error else r.name,
                        "code": r.error["code"] if r.error else None,
                        "phase_name": PHASE_NAMES.get(r.phase, r.phase), "value": _r(r.value, 3),
                        "range": list(r.range), "unit": r.unit, "evidence_frame": r.frame,
                        "cause": r.error.get("cause") if r.error else "",
                        "drill": r.error.get("drill") if r.error else "",
                        "confidence": round(r.confidence, 2), "low_confidence": r.confidence < LOW_CONFIDENCE,
                        "note": r.note}
                       for r in self.card.issues],
        }


def _r(x: float, nd: int = 1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _apply_confidence(meas: dict[str, Measurement], standard: Standard, seq: PoseSequence, phases: Phases,
                      fps_assumed: bool, source: dict[str, tuple[PoseSequence, Phases]]) -> None:
    """按关键点可见度和帧率给每个指标打可信度；可见度太低的指标不评分。"""
    for ind in standard.indicators:
        name = ind.metric_name
        m = meas.get(name)
        if m is None or not m.available:
            continue
        sq, ph = source.get(name, (seq, phases))
        joints = sorted(METRIC_JOINTS.get(name, ()))
        notes = []
        conf = 1.0
        if joints:
            a, b = ph.ranges().get(ind.phase, (0, sq.n_frames))
            a, b = max(0, a), min(sq.n_frames, max(b, a + 1))
            # 测量的可靠程度取决于最看不清的那个关键点
            vis = float(np.nanmin(np.nanmean(sq.image[a:b][:, joints, 2], axis=0))) if b > a else 1.0
            conf = float(np.clip((vis - 0.3) / 0.4, 0, 1))
            if conf < 1:
                notes.append(f"相关关键点可见度 {vis:.2f}")
        if name in TIME_BASED:
            if fps_assumed:
                conf, _ = min(conf, 0.5), notes.append("拍摄帧率为推测值")
            elif sq.fps < 50:
                conf, _ = 0.0, notes.append(f"帧率 {sq.fps:.0f} 帧/秒，不足以测量时间")
            elif sq.fps < 100:
                conf, _ = min(conf, 0.6), notes.append(f"帧率 {sq.fps:.0f} 帧/秒偏低")
        if name in CONTACT_INSTANT and sq.fps < 60:
            conf = min(conf, 0.55)
            notes.append(f"帧率 {sq.fps:.0f} 帧/秒，击球帧可能有一帧误差")
        m.confidence = conf
        if conf < MIN_CONFIDENCE:
            m.available = False
            if not (name in TIME_BASED and sq.fps < 50 and not fps_assumed):
                notes.append("关键点被遮挡，本项不评分")
        if notes:
            m.note = "；".join(([m.note] if m.note else []) + notes)


def analyze(seq: PoseSequence, stroke: str | Standard = "forehand_clear", ctx: Context | None = None,
            back: PoseSequence | None = None, net_direction: int | None = None,
            phases: Phases | None = None, fps_assumed: bool = False) -> Analysis:
    """phases 不为空时沿用给定分期（例如评估“理想自我”时沿用学生本人的动作节奏）。
    fps_assumed：拍摄帧率是推测的（慢动作导出），时间类指标可信度打折。"""
    standard = stroke if isinstance(stroke, Standard) else load_standard(stroke)
    ctx = ctx or Context()
    if ctx.template is None and any(i.metric_name == "template_dtw" for i in standard.indicators):
        from peskill.analysis.standard_builder import load_template
        ctx = replace(ctx, template=load_template(standard.stroke))
    handed = seq.handedness
    side = clean(seq)
    kin = Kinematics(side, net_direction)
    phases = phases or detect_phases(kin)
    names = [ind.metric_name for ind in standard.indicators]
    meas = measure_all(kin, phases, ctx, names)

    back_clean = None
    source: dict[str, tuple[PoseSequence, Phases]] = {}
    if back is not None:
        back_clean = clean(back)
        kb = Kinematics(back_clean, net_direction)
        pb = detect_phases(kb)
        mb = measure_all(kb, pb, ctx, names)
        for n in names:
            if mb[n].available and (n in PREFER_BACK or not meas[n].available):
                m = mb[n]
                m.note = (m.note + "；" if m.note else "") + "身后机位"
                meas[n] = m
                source[n] = (back_clean, pb)

    _apply_confidence(meas, standard, side, phases, fps_assumed, source)
    card = score(standard, meas)
    return Analysis(standard, side, kin, phases, meas, card, back_clean, {"handedness": handed})


# ======================================================================
# 整段视频：击球检测 → 拍摄质量检查 → 逐次分析 → 一致性
# ======================================================================
class NoStrokeError(ValueError):
    """视频中没有可分析的击球动作。"""

    def __init__(self, item: QualityItem, detection: Detection):
        super().__init__(f"{item.message}{item.hint}")
        self.code, self.item, self.detection = "NO_STROKE", item, detection


@dataclass
class ClipAnalysis:
    strokes: list[Analysis]
    segments: list[StrokeSegment]
    main: int                          # 代表性击球（总分居中的一次）
    quality: list[QualityItem]
    handedness: str                    # 实际使用的持拍手
    fps: float                         # 实际使用的帧率
    fps_assumed: bool
    file_fps: float

    @property
    def main_analysis(self) -> Analysis:
        return self.strokes[self.main]

    @property
    def main_segment(self) -> StrokeSegment:
        return self.segments[self.main]

    def report(self) -> dict:
        """代表性击球的报告，帧号换算到原视频；附拍摄质量、各次击球与一致性。"""
        seg = self.main_segment
        rep = shift_frames(self.main_analysis.to_dict(), seg.start)
        rep["segment"] = {"start_frame": seg.start, "end_frame": seg.end, "contact_frame": seg.contact}
        order = {"error": 0, "warn": 1, "info": 2}
        items = sorted(self.quality, key=lambda q: order[q.level])
        rep["quality"] = {"level": _worst(items), "items": [q.to_dict() for q in items]}
        rep["strokes"] = [{"index": i + 1, "contact_frame": sg.contact, "contact_s": round(sg.contact / self.fps, 3),
                           "start_frame": sg.start, "end_frame": sg.end, "total": a.to_dict()["total"],
                           "issues": [x.error["name"] if x.error else x.name for x in a.card.issues[:3]],
                           "main": i == self.main}
                          for i, (sg, a) in enumerate(zip(self.segments, self.strokes))]
        rep["consistency"] = consistency(self.strokes)
        rep["analysis_fps"] = {"fps": self.fps, "assumed": self.fps_assumed, "file_fps": self.file_fps}
        return rep


def _worst(items: list[QualityItem]) -> str:
    levels = {q.level for q in items}
    return "error" if "error" in levels else "warn" if "warn" in levels else "ok"


def shift_frames(rep: dict, offset: int) -> dict:
    """把分段内的帧号换算成原视频中的帧号。"""
    if offset == 0:
        return rep
    fps = rep["fps"]
    for ph in rep["phases"].values():
        for k in ("start_frame", "end_frame"):
            ph[k] += offset
        ph["start_s"], ph["end_s"] = round(ph["start_frame"] / fps, 3), round(ph["end_frame"] / fps, 3)
    rep["contact_frame"] += offset
    for coll in (rep["indicators"], rep["issues"]):
        for it in coll:
            if it.get("evidence_frame") is not None:
                it["evidence_frame"] += offset
    return rep


def consistency(strokes: list[Analysis]) -> dict | None:
    """多次击球的稳定性：总分波动，以及半数以上击球都出现的“稳定问题”。"""
    if len(strokes) < 2:
        return None
    totals = [a.card.total for a in strokes if not np.isnan(a.card.total)]
    counts: dict[str, dict] = {}
    for a in strokes:
        for r in a.card.issues:
            c = counts.setdefault(r.id, {"id": r.id, "name": r.error["name"] if r.error else r.name, "count": 0})
            c["count"] += 1
    need = math.ceil(len(strokes) / 2)
    return {"n": len(strokes),
            "mean_total": round(float(np.mean(totals)), 1) if totals else None,
            "std_total": round(float(np.std(totals)), 1) if totals else None,
            "recurring_issues": sorted([c for c in counts.values() if c["count"] >= need],
                                       key=lambda c: -c["count"]),
            "occasional_issues": sorted([c for c in counts.values() if c["count"] < need],
                                        key=lambda c: -c["count"])}


# 推测慢动作倍率时用的正常击球手腕峰值速度（躯干长/秒）。合成数据约 24，
# 按手腕 9~12 m/s、躯干约 0.5 m 估算约 18~24；用真实视频验证后再调整。
REF_PEAK_SPEED = 22.0


def guess_slowmo_factor(segments: list[StrokeSegment], fps: float) -> int | None:
    """文件帧率 ≤60 时，若手腕峰值速度远低于正常击球，推测是慢动作导出，返回倍率（4 或 8）。

    只用速度、不用时长：分期检测用的是固定时间窗口，时间被拉长后挥拍时长会被截短，不可靠。
    """
    if fps > 60 or not segments:
        return None
    peak = float(np.median([s.peak_speed for s in segments]))
    est = REF_PEAK_SPEED / max(peak, 1e-6)
    if est < 2.5:
        return None
    return 8 if est >= math.sqrt(32) else 4


def _with(seq: PoseSequence | None, **kw) -> PoseSequence | None:
    if seq is None:
        return None
    meta = dict(seq.meta, **kw.pop("meta", {}))
    return replace(seq, meta=meta, **kw)


def analyze_clip(side: PoseSequence, stroke: str | Standard = "forehand_clear", ctx: Context | None = None,
                 back: PoseSequence | None = None, fps_given: bool = False) -> ClipAnalysis:
    """分析整段视频（可能包含 0 次、1 次或多次击球）。

    fps_given：用户明确给出了拍摄帧率；为 False 且文件帧率 ≤60 时会检查是否为慢动作导出。
    没有可分析的击球时抛出 NoStrokeError。
    """
    standard = stroke if isinstance(stroke, Standard) else load_standard(stroke)
    zone = standard.contact_zone
    quality: list[QualityItem] = []
    file_fps = float(side.meta.get("file_fps") or side.fps)

    det = find_strokes(side, zone)
    if not det.segments:
        other = "left" if side.handedness == "right" else "right"
        det2 = find_strokes(_with(side, handedness=other), zone)
        if not det2.segments:
            raise NoStrokeError(no_stroke_item(det.reason), det)
        side, back, det = _with(side, handedness=other), _with(back, handedness=other), det2
        hand_cn = {"right": "右手", "left": "左手"}
        quality.append(QualityItem("HAND_SWITCHED", "warn",
                                   f"视频中是{hand_cn[other]}在挥拍，与所选的{hand_cn[{'left': 'right', 'right': 'left'}[other]]}持拍不一致，"
                                   f"已按{hand_cn[other]}持拍分析。", "如果判断有误，请检查持拍手选择后重新分析。"))

    fps_assumed = False
    if not fps_given:
        factor = guess_slowmo_factor(det.segments, side.fps)
        if factor:
            new_fps = side.fps * factor
            side = _with(side, fps=new_fps, meta={"capture_fps_assumed": new_fps})
            back = _with(back, fps=back.fps * factor) if back is not None and back.fps <= 60 else back
            det = find_strokes(side, zone)
            if not det.segments:
                raise NoStrokeError(no_stroke_item(det.reason), det)
            fps_assumed = True
            quality.append(QualityItem(
                "SLOWMO_ASSUMED", "warn",
                f"动作速度明显慢于正常击球，判断这是慢动作视频（文件帧率 {file_fps:.0f} 帧/秒），"
                f"已按拍摄帧率 {new_fps:.0f} 帧/秒分析。",
                f"如果实际拍摄帧率不是 {new_fps:.0f}，请填写正确的拍摄帧率后重新分析"
                "（例如 iPhone 慢动作可在“设置 → 相机 → 录制慢动作”中查看）。"))

    back_segments: list[StrokeSegment | None] = [None] * len(det.segments)
    if back is not None:
        bdet = find_strokes(back, zone)
        if len(bdet.segments) == len(det.segments):
            back_segments = list(bdet.segments)
        else:
            quality.append(QualityItem("BACK_MISMATCH", "warn",
                                       f"侧面视频检测到 {len(det.segments)} 次击球，身后视频检测到 {len(bdet.segments)} 次，"
                                       "无法一一对应，本次只用侧面视频分析。",
                                       "两个机位请同时开始、同时结束录制，每段只包含相同的几次击球。"))

    if len(det.segments) > 1 and ctx is not None and ctx.landing_depth is not None:
        ctx = replace(ctx, landing_depth=None)
        quality.append(QualityItem("LANDING_SKIPPED", "info", "这段视频有多次击球，无法确定落点对应哪一次，本次不评落点深度。",
                                   "需要评落点时，请每段视频只拍一次击球。"))
    strokes = []
    for seg, bseg in zip(det.segments, back_segments):
        b = back.slice(bseg.start, bseg.end) if bseg is not None else None
        strokes.append(analyze(side.slice(seg.start, seg.end), standard, ctx, back=b, fps_assumed=fps_assumed))

    totals = np.array([a.card.total for a in strokes], float)
    if np.isnan(totals).all():
        main = 0
    else:
        med = np.nanmedian(totals)
        main = int(np.nanargmin(np.abs(totals - med)))

    quality += check_footage(side, det.segments[main].swing)
    # （排序放在最后，service 追加的提示也会按等级显示）
    if len(strokes) > 1:
        quality.append(QualityItem("MULTI_STROKE", "info",
                                   f"检测到 {len(strokes)} 次击球，已分别分析；报告展示总分居中的第 {main + 1} 次，"
                                   "并统计了每次都出现的稳定问题。"))
    order = {"error": 0, "warn": 1, "info": 2}
    quality.sort(key=lambda q: order[q.level])
    return ClipAnalysis(strokes, det.segments, main, quality, side.handedness, side.fps, fps_assumed, file_fps)
