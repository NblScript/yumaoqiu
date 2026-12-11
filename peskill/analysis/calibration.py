"""用专家评分校准指标权重，并检验系统评分的可信度。

校准：在"贴近专家评分"与"不偏离教练给的初始权重"之间折中，
    min ||S w - y||^2 + λ ||w - w0||^2,  w ≥ 0
用增广矩阵转为非负最小二乘（NNLS）求解。
检验：Pearson/Spearman 相关、平均绝对误差、评分者间一致性 ICC。
注意：校准与检验必须按"人"划分数据，同一名学生的视频不能同时出现在两边。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import nnls


@dataclass
class Calibration:
    ids: list[str]
    weights: np.ndarray
    lam: float

    def as_dict(self) -> dict[str, float]:
        return {i: float(w) for i, w in zip(self.ids, self.weights)}


def _fill(S: np.ndarray) -> np.ndarray:
    """不可测的指标（NaN）用该样本其余指标的平均分代替，避免影响加权。"""
    S = S.copy()
    row_mean = np.nanmean(S, axis=1, keepdims=True)
    row_mean = np.where(np.isnan(row_mean), 0.5, row_mean)
    return np.where(np.isnan(S), row_mean, S)


def predict(S: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """指标得分矩阵 (n, m) → 0~100 的总分。"""
    S = _fill(S)
    return 100.0 * S @ weights / max(weights.sum(), 1e-9)


def fit_weights(S: np.ndarray, y: np.ndarray, ids: list[str], w0: np.ndarray, lam: float = 1.0) -> Calibration:
    """S：指标得分 (n, m)，取值 0~1；y：专家评分，任意量纲（内部线性缩放到 0~1）。"""
    S = _fill(np.asarray(S, float))
    y = np.asarray(y, float)
    y01 = (y - y.min()) / (y.max() - y.min() + 1e-9)
    w0 = np.asarray(w0, float)
    w0n = w0 / w0.sum()
    A = np.vstack([S, np.sqrt(lam) * np.eye(S.shape[1])])
    b = np.concatenate([y01, np.sqrt(lam) * w0n])
    w, _ = nnls(A, b)
    if w.sum() <= 0:
        w = w0n.copy()
    return Calibration(list(ids), w / w.sum(), lam)


def agreement(system: np.ndarray, expert: np.ndarray) -> dict[str, float]:
    system, expert = np.asarray(system, float), np.asarray(expert, float)
    ok = ~(np.isnan(system) | np.isnan(expert))
    s, e = system[ok], expert[ok]
    # 把专家分线性映射到 0~100 再算误差，便于解读
    e100 = 100 * (e - e.min()) / (e.max() - e.min() + 1e-9)
    return {
        "n": int(ok.sum()),
        "pearson_r": float(stats.pearsonr(s, e)[0]),
        "spearman_rho": float(stats.spearmanr(s, e)[0]),
        "mae_0_100": float(np.mean(np.abs(s - e100))),
    }


def icc(ratings: np.ndarray) -> dict[str, float]:
    """评分者间一致性。ratings：(n 个视频, k 名评分者)。返回 ICC(2,1) 与 ICC(2,k)。"""
    X = np.asarray(ratings, float)
    X = X[~np.isnan(X).any(axis=1)]
    n, k = X.shape
    grand = X.mean()
    ss_r = k * np.sum((X.mean(axis=1) - grand) ** 2)
    ss_c = n * np.sum((X.mean(axis=0) - grand) ** 2)
    ss_t = np.sum((X - grand) ** 2)
    ss_e = ss_t - ss_r - ss_c
    msr, msc, mse = ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    return {"n": n, "k": k, "icc_2_1": float(icc21), "icc_2_k": float(icc2k)}


def group_cv(S: np.ndarray, y: np.ndarray, groups: np.ndarray, ids: list[str], w0: np.ndarray,
             lam: float = 1.0) -> dict[str, float]:
    """按学生分组的留一组交叉验证：每次留出一名学生的全部视频做测试。"""
    S, y, groups = np.asarray(S, float), np.asarray(y, float), np.asarray(groups)
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        cal = fit_weights(S[~test], y[~test], ids, w0, lam)
        pred[test] = predict(S[test], cal.weights)
    res = agreement(pred, y)
    res["baseline_pearson_r"] = agreement(predict(S, np.asarray(w0, float)), y)["pearson_r"]
    return res
