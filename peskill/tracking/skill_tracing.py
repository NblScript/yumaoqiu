"""运动技能追踪：把教育领域的贝叶斯知识追踪（BKT）迁移到动作技能学习。

每个技术指标视为一个"技能点"。每次测评中，该指标得分 ≥ 0.8 记为一次"正确表现"，
否则记为"错误表现"。模型据此动态估计学生对每个技能点的掌握概率，
并考虑遗忘（两次测评间隔越久，掌握概率衰减越多），预测下次表现、推荐优先练习的技能点。

参数（初始掌握、学习、失误、猜中、遗忘率）可用全班历史数据拟合（fit_params）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from peskill.analysis.scoring import PASS_SCORE


@dataclass
class BKTParams:
    p_init: float = 0.3     # 初始已掌握的概率
    p_learn: float = 0.2    # 每次练习后由未掌握变为掌握的概率
    p_slip: float = 0.1     # 已掌握但这次没做好
    p_guess: float = 0.2    # 未掌握但这次碰巧做好
    forget_per_week: float = 0.05   # 每周遗忘率


@dataclass
class SkillState:
    p_mastery: float
    n_obs: int = 0
    last_day: float | None = None
    history: list[tuple[float, int, float]] = field(default_factory=list)  # (天, 观测, 更新后掌握度)


def _forget(p: float, days: float, params: BKTParams) -> float:
    if days <= 0:
        return p
    keep = (1 - params.forget_per_week) ** (days / 7.0)
    return p * keep


def update(state: SkillState, correct: int, day: float, params: BKTParams) -> SkillState:
    p = state.p_mastery
    if state.last_day is not None:
        p = _forget(p, day - state.last_day, params)
    if correct:
        num = p * (1 - params.p_slip)
        post = num / (num + (1 - p) * params.p_guess)
    else:
        num = p * params.p_slip
        post = num / (num + (1 - p) * (1 - params.p_guess))
    p_next = post + (1 - post) * params.p_learn
    state.history.append((day, int(correct), p_next))
    return SkillState(p_next, state.n_obs + 1, day, state.history)


def p_correct(p_mastery: float, params: BKTParams) -> float:
    return p_mastery * (1 - params.p_slip) + (1 - p_mastery) * params.p_guess


class SkillTracker:
    """一名学生的全部技能点状态。"""

    def __init__(self, params: dict[str, BKTParams] | BKTParams | None = None):
        self._params = params or BKTParams()
        self.states: dict[str, SkillState] = {}

    def params(self, skill: str) -> BKTParams:
        if isinstance(self._params, dict):
            return self._params.get(skill, BKTParams())
        return self._params

    def observe(self, day: float, indicator_scores: dict[str, float]) -> None:
        for skill, s in indicator_scores.items():
            if s is None or np.isnan(s):
                continue
            pr = self.params(skill)
            st = self.states.get(skill, SkillState(pr.p_init))
            self.states[skill] = update(st, int(s >= PASS_SCORE), day, pr)

    def mastery(self, day: float | None = None) -> dict[str, float]:
        out = {}
        for k, st in self.states.items():
            p = st.p_mastery
            if day is not None and st.last_day is not None:
                p = _forget(p, day - st.last_day, self.params(k))
            out[k] = p
        return out

    def predict_next(self, day: float | None = None) -> dict[str, float]:
        return {k: p_correct(p, self.params(k)) for k, p in self.mastery(day).items()}

    def recommend(self, weights: dict[str, float], top: int = 3, day: float | None = None) -> list[tuple[str, float]]:
        """优先级 = (1 - 掌握概率) × 指标权重，取最高的几个。"""
        m = self.mastery(day)
        pri = {k: (1 - p) * weights.get(k, 1.0) for k, p in m.items()}
        return sorted(pri.items(), key=lambda kv: kv[1], reverse=True)[:top]


def _loglik(seqs: list[list[int]], prm: BKTParams) -> float:
    ll = 0.0
    for obs in seqs:
        p = prm.p_init
        for o in obs:
            pc = p_correct(p, prm)
            ll += np.log(pc if o else 1 - pc)
            st = update(SkillState(p), o, 0, prm)
            p = st.p_mastery
    return ll


def fit_params(seqs: list[list[int]]) -> BKTParams:
    """用全班某个技能点的观测序列（每名学生一条 0/1 序列）网格搜索拟合 BKT 参数。"""
    grid = product([0.1, 0.3, 0.5], [0.05, 0.1, 0.2, 0.3], [0.05, 0.1, 0.2], [0.1, 0.2, 0.3])
    best, best_ll = BKTParams(), -np.inf
    for pi, pl, ps, pg in grid:
        prm = BKTParams(pi, pl, ps, pg)
        ll = _loglik(seqs, prm)
        if ll > best_ll:
            best, best_ll = prm, ll
    return best


def prediction_auc(seqs: list[list[int]], prm: BKTParams) -> float:
    """逐步预测"下一次是否做对"的 AUC，用来检验追踪模型的预测能力。"""
    ys, ps = [], []
    for obs in seqs:
        p = prm.p_init
        for o in obs:
            ps.append(p_correct(p, prm)); ys.append(o)
            p = update(SkillState(p), o, 0, prm).p_mastery
    ys, ps = np.array(ys), np.array(ps)
    pos, neg = ps[ys == 1], ps[ys == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
