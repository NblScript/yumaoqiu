"""动态时间规整（DTW）：把学生动作与标准动作在时间上对齐后比较轨迹。"""
from __future__ import annotations

import numpy as np

from peskill.analysis.kinematics import Kinematics, angle_at, segment_angle
from peskill.core import pose as P


def arm_features(k: Kinematics) -> np.ndarray:
    """逐帧特征：上臂方向、前臂方向、肘角、手腕相对肩的位置（与体型无关）。"""
    up = segment_angle(k.p(P.R_SHOULDER), k.p(P.R_ELBOW)) / 180.0
    fo = segment_angle(k.p(P.R_ELBOW), k.p(P.R_WRIST)) / 180.0
    el = angle_at(k.p(P.R_SHOULDER), k.p(P.R_ELBOW), k.p(P.R_WRIST)) / 180.0
    rel = (k.p(P.R_WRIST) - k.p(P.R_SHOULDER)) / k.torso
    return np.column_stack([up - up.mean(), fo - fo.mean(), el, rel])


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = 0.3) -> tuple[float, list[tuple[int, int]]]:
    """带 Sakoe-Chiba 约束带的 DTW，返回平均每步距离与对齐路径。"""
    n, m = len(a), len(b)
    w = max(int(band * max(n, m)), abs(n - m) + 1)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        d = np.linalg.norm(b[lo - 1:hi] - a[i - 1], axis=1)
        for jj, j in enumerate(range(lo, hi + 1)):
            cost[i, j] = d[jj] + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    # 回溯路径
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return float(cost[n, m] / len(path)), path
