"""一次完整分析：关键点序列 → 预处理 → 分期 → 指标 → 评分 → 诊断报告。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from peskill.analysis.kinematics import Kinematics
from peskill.analysis.metrics import Context, Measurement, measure_all
from peskill.analysis.phases import PHASE_NAMES, Phases, detect_phases
from peskill.analysis.preprocess import clean
from peskill.analysis.scoring import ScoreCard, score
from peskill.analysis.standards import Standard, load_standard
from peskill.core.pose import PoseSequence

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
                "error": r.error,
            } for r in self.card.indicators],
            "issues": [{"id": r.id, "name": r.error["name"] if r.error else r.name,
                        "code": r.error["code"] if r.error else None,
                        "phase_name": PHASE_NAMES.get(r.phase, r.phase), "value": _r(r.value, 3),
                        "range": list(r.range), "unit": r.unit, "evidence_frame": r.frame,
                        "cause": r.error.get("cause") if r.error else "",
                        "drill": r.error.get("drill") if r.error else ""}
                       for r in self.card.issues],
        }


def _r(x: float, nd: int = 1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def analyze(seq: PoseSequence, stroke: str | Standard = "forehand_clear", ctx: Context | None = None,
            back: PoseSequence | None = None, net_direction: int | None = None,
            phases: Phases | None = None) -> Analysis:
    """phases 不为空时沿用给定分期（例如评估“理想自我”时沿用学生本人的动作节奏）。"""
    standard = stroke if isinstance(stroke, Standard) else load_standard(stroke)
    ctx = ctx or Context()
    handed = seq.handedness
    side = clean(seq)
    kin = Kinematics(side, net_direction)
    phases = phases or detect_phases(kin)
    names = [ind.metric_name for ind in standard.indicators]
    meas = measure_all(kin, phases, ctx, names)

    back_clean = None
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

    card = score(standard, meas)
    return Analysis(standard, side, kin, phases, meas, card, back_clean, {"handedness": handed})
