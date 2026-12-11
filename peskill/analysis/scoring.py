"""区间评分模型。

单项指标落在合理区间 [L, U] 内得满分 1，超出部分按距离平滑扣分：
    s = exp(-(d / tolerance)^2)
阶段分 = 阶段内指标按权重加权平均；总分 = 100 × 各阶段分按阶段权重加权。
不可测的指标不参与计算，权重在剩余指标间重新归一化，并在报告中注明覆盖率。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from peskill.analysis.metrics import Measurement
from peskill.analysis.standards import Indicator, Standard

PASS_SCORE = 0.8  # 单项得分达到该值视为"掌握"（技能追踪中作为一次正确观测）


def interval_score(x: float, lo: float, hi: float, tolerance: float) -> float:
    if np.isnan(x):
        return float("nan")
    if lo <= x <= hi:
        return 1.0
    d = lo - x if x < lo else x - hi
    return float(np.exp(-(d / tolerance) ** 2))


@dataclass
class IndicatorResult:
    id: str
    name: str
    phase: str
    unit: str
    value: float
    range: tuple[float, float]
    score: float
    weight: float
    available: bool
    frame: int | None
    note: str = ""
    error: dict | None = None   # 触发的错误（来自错误库）
    confidence: float = 1.0

    @property
    def status(self) -> str:
        if not self.available:
            return "不可测"
        if self.score >= 0.999:
            return "达标"
        return "接近" if self.score >= PASS_SCORE else "需改进"


@dataclass
class ScoreCard:
    indicators: list[IndicatorResult]
    phase_scores: dict[str, float]
    total: float
    coverage: float                    # 可测指标权重占比
    issues: list[IndicatorResult] = field(default_factory=list)


def _error_for(ind: Indicator, value: float) -> dict | None:
    lo, hi = ind.range
    if value < lo:
        return ind.errors.get("low")
    if value > hi:
        return ind.errors.get("high")
    return None


def score(standard: Standard, measurements: dict[str, Measurement]) -> ScoreCard:
    results: list[IndicatorResult] = []
    for ind in standard.indicators:
        m = measurements.get(ind.metric_name, Measurement(available=False, note="未计算"))
        s = interval_score(m.value, *ind.range, ind.tolerance) if m.available else float("nan")
        err = _error_for(ind, m.value) if m.available and s < 0.999 else None
        results.append(IndicatorResult(ind.id, ind.name, ind.phase, ind.unit, m.value, ind.range, s,
                                       ind.weight, m.available, m.frame, m.note, err, m.confidence))

    phase_scores: dict[str, float] = {}
    for phase in standard.phase_weights:
        rs = [r for r in results if r.phase == phase and r.available and not np.isnan(r.score)]
        if rs:
            w = np.array([r.weight for r in rs])
            if w.sum() <= 0:          # 校准后某阶段权重全为 0 时，阶段分按等权展示
                w = np.ones(len(rs))
            phase_scores[phase] = float(np.dot(w, [r.score for r in rs]) / w.sum())

    valid = [r for r in results if r.available and not np.isnan(r.score)]
    if standard.calibrated:
        # 校准权重是在“全部指标直接加权”的模型上拟合的，总分也按同一模型计算
        w = np.array([r.weight for r in valid])
        total = 100.0 * float(np.dot(w, [r.score for r in valid]) / w.sum()) if valid and w.sum() > 0 \
            else float("nan")
    else:
        pw = {p: standard.phase_weights[p] for p in phase_scores}
        total = 100.0 * sum(pw[p] * phase_scores[p] for p in pw) / sum(pw.values()) if pw else float("nan")

    all_w = sum(ind.weight for ind in standard.indicators)
    cov_w = sum(r.weight for r in results if r.available)
    issues = sorted([r for r in results if r.available and r.score < 0.999],
                    key=lambda r: (1 - r.score) * r.weight * standard.phase_weights.get(r.phase, 0) * r.confidence,
                    reverse=True)
    return ScoreCard(results, phase_scores, total, cov_w / all_w if all_w else 0.0, issues)
