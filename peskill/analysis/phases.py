"""击球事件检测与五阶段动作分期。

v0.1 采用基于速度曲线的规则方法：
- 击球帧：持拍手腕（有球拍时用拍头）速度峰值附近、手腕最高的一帧；
- 加速起点：击球前 0.6 秒内速度的最低点（引拍结束、开始向前挥拍）；
- 引拍起点：从加速起点往前，手腕由静止开始运动的时刻；
- 随挥结束：击球后速度回落到阈值以下的时刻。
数据积累后可替换为时序分类模型，接口保持不变。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from peskill.analysis.kinematics import Kinematics
from peskill.core import pose as P

PHASE_NAMES = {
    "preparation": "准备",
    "backswing": "引拍",
    "acceleration": "挥拍加速",
    "contact": "击球",
    "follow_through": "随挥",
    "effect": "击球效果",
}


@dataclass
class Phases:
    start: int
    backswing_start: int
    accel_start: int
    contact: int
    follow_end: int
    end: int

    def ranges(self) -> dict[str, tuple[int, int]]:
        """各阶段的帧区间（左闭右开）。"""
        return {
            "preparation": (self.start, self.backswing_start),
            "backswing": (self.backswing_start, self.accel_start),
            "acceleration": (self.accel_start, self.contact),
            "contact": (max(self.contact - 1, 0), self.contact + 2),
            "follow_through": (self.contact + 1, self.follow_end + 1),
        }

    def to_dict(self) -> dict:
        return asdict(self)


def detect_phases(kin: Kinematics, onset_ratio: float = 0.15) -> Phases:
    n = kin.seq.n_frames
    fps = kin.fps
    speed = kin.racket_head_speed()
    if speed is None:
        speed = kin.wrist_speed
    speed = np.nan_to_num(speed)

    peak = int(np.argmax(speed))
    thr = onset_ratio * speed[peak]

    # 击球帧：峰值附近（±0.04 秒）手腕最高的一帧
    w = max(1, int(round(0.04 * fps)))
    lo, hi = max(0, peak - w), min(n, peak + w + 1)
    wrist_y = kin.p(P.R_WRIST)[:, 1]
    contact = lo + int(np.argmax(wrist_y[lo:hi]))

    # 加速起点：击球前 0.6 秒窗口内速度最低点
    a_lo = max(0, contact - int(round(0.6 * fps)))
    if contact - a_lo >= 2:
        accel_start = a_lo + int(np.argmin(speed[a_lo:contact]))
    else:
        accel_start = max(0, contact - 1)

    # 引拍起点：从加速起点往前找，允许中途短暂的速度低谷（≤0.15 秒），
    # 直到出现一段较长的静止，静止结束处即为引拍起点
    max_gap = int(round(0.15 * fps))
    t, gap, last_moving = accel_start - 1, 0, None
    while t >= 0:
        if speed[t] >= thr:
            last_moving, gap = t, 0
        else:
            gap += 1
            if gap > max_gap and last_moving is not None:
                break
        t -= 1
    if last_moving is None or last_moving >= accel_start - 1:
        backswing_start = max(0, accel_start - int(round(0.5 * fps)))
    else:
        backswing_start = last_moving

    # 随挥结束：击球 0.1 秒后速度降到阈值以下
    t = min(n - 1, contact + int(round(0.1 * fps)))
    while t < n - 1 and speed[t] >= thr:
        t += 1
    follow_end = t

    return Phases(0, backswing_start, accel_start, contact, follow_end, n - 1)
