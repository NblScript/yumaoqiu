"""“理想自我”示范生成（v0.1：骨架级）。

思路：保留学生本人的骨骼长度、身体比例和整体动作节奏，只在诊断出问题的阶段，
对相关肢体做最小幅度的旋转修正，使对应指标回到合理区间，得到“自己做对了是什么样”。
修正幅度在时间上平滑过渡，避免动作突变。

v0.1 在二维骨架上做运动学修正；后续版本可替换为基于专家动作先验的生成模型
（参见 ExpertEdit 等工作），接口保持 make_ideal(analysis) -> PoseSequence 不变。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from peskill.analysis.kinematics import angle_at
from peskill.core import pose as P
from peskill.core.pose import PoseSequence
from peskill.pipeline import Analysis

ARM_R = (P.R_SHOULDER, P.R_ELBOW, P.R_WRIST, (P.R_PINKY, P.R_INDEX, P.R_THUMB))
ARM_L = (P.L_SHOULDER, P.L_ELBOW, P.L_WRIST, (P.L_PINKY, P.L_INDEX, P.L_THUMB))


@dataclass
class Correction:
    indicator: str
    name: str
    frame: int
    delta_deg: float
    joints: list[int]      # 被修正的关键点（渲染时高亮）


def _rot(pts: np.ndarray, center: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts - center) @ R.T + center


def _rotate_arm(xy: np.ndarray, f: int, arm, deg: float, about_elbow: bool = False) -> None:
    sh, el, wr, hand = arm
    moving = [wr, *hand] if about_elbow else [el, wr, *hand]
    center = xy[f, el] if about_elbow else xy[f, sh]
    xy[f, moving] = _rot(xy[f, moving], center, deg)


def _search(objective, ok, frame_xy: np.ndarray, apply) -> float | None:
    """在 ±120° 内找满足 ok() 的最小旋转角；都不满足时返回使 objective 最大的角度。"""
    best, best_val = None, -np.inf
    for d in sorted(np.arange(-120, 121, 1.0), key=abs):
        trial = frame_xy.copy()
        apply(trial, d)
        v = objective(trial)
        if ok(v):
            return float(d)
        if v > best_val:
            best, best_val = float(d), v
    return best


def _weights(n: int, a: int, b: int, peak: int, ramp: int) -> np.ndarray:
    """在 [a, b) 内为 1（以 peak 为中心），两侧各用 ramp 帧余弦过渡到 0。"""
    w = np.zeros(n)
    a, b = max(0, min(a, peak)), min(n, max(b, peak + 1))
    w[a:b] = 1.0
    for i in range(1, ramp + 1):
        v = 0.5 * (1 + np.cos(np.pi * i / (ramp + 1)))
        if a - i >= 0:
            w[a - i] = max(w[a - i], v)
        if b - 1 + i < n:
            w[b - 1 + i] = max(w[b - 1 + i], v)
    return w


def make_ideal(an: Analysis, margin: float = 0.1) -> tuple[PoseSequence, list[Correction]]:
    seq, kin, ph = an.seq, an.kin, an.phases
    xy = seq.xy().copy()
    n = seq.n_frames
    torso = kin.torso
    ramp = max(2, int(0.08 * seq.fps))
    ranges = ph.ranges()
    corrections: list[Correction] = []
    issues = {r.id: r for r in an.card.issues}

    def plan(iid, arm, about_elbow, objective, target_ok, window):
        r = issues[iid]
        f = r.frame if r.frame is not None else ph.contact
        def apply(frame_arr, d):
            tmp = frame_arr[None]
            _rotate_arm(tmp, 0, arm, d, about_elbow)
        d = _search(objective, target_ok, xy[f], apply)
        if d is None or d == 0:
            return
        w = _weights(n, window[0], window[1], f, ramp)
        for t in np.nonzero(w)[0]:
            _rotate_arm(xy, int(t), arm, d * w[t], about_elbow)
        joints = [arm[2], *arm[3]] + ([] if about_elbow else [arm[1]])
        corrections.append(Correction(iid, r.name, f, d, joints))

    ind = {i.id: i for i in an.standard.indicators}
    if "elbow_height" in issues:
        lo = ind["elbow_height"].range[0] + margin
        plan("elbow_height", ARM_R, False, lambda a: (a[P.R_ELBOW, 1] - a[P.R_SHOULDER, 1]) / torso,
             lambda v: v >= lo, ranges["backswing"])
    if "offhand_raise" in issues:
        lo = ind["offhand_raise"].range[0] + margin
        plan("offhand_raise", ARM_L, False, lambda a: (a[P.L_WRIST, 1] - a[P.L_SHOULDER, 1]) / torso,
             lambda v: v >= lo, ranges["backswing"])
    if "contact_arm_angle" in issues or "contact_front" in issues:
        hi = ind["contact_arm_angle"].range[1] - 5 if "contact_arm_angle" in ind else 25
        lo_f = ind["contact_front"].range[0] + margin if "contact_front" in ind else -1e9
        nd = kin.net_direction

        def arm_obj(a):
            v = a[P.R_WRIST] - a[P.R_SHOULDER]
            ang = np.degrees(np.arctan2(abs(v[0]), v[1]))
            front = v[0] * nd / torso
            return -max(ang - hi, 0) / 10 - max(lo_f - front, 0)
        key = "contact_arm_angle" if "contact_arm_angle" in issues else "contact_front"
        a, b = ranges["acceleration"][0] + (ranges["acceleration"][1] - ranges["acceleration"][0]) // 2, ph.contact + 1
        plan(key, ARM_R, False, arm_obj, lambda v: v >= 0, (a, b))
    if "elbow_extension" in issues:
        lo = ind["elbow_extension"].range[0] + 5
        plan("elbow_extension", ARM_R, True,
             lambda a: float(angle_at(a[P.R_SHOULDER], a[P.R_ELBOW], a[P.R_WRIST])),
             lambda v: v >= lo, (ph.contact - ramp, ph.contact + 1))

    image = seq.image.copy()
    image[..., 0] = xy[..., 0] / seq.width
    image[..., 1] = -xy[..., 1] / seq.height
    ideal = PoseSequence(image, seq.fps, seq.width, seq.height, seq.view, "right", None, seq.racket,
                         dict(seq.meta, ideal_self=True))
    return ideal, corrections


UNSUPPORTED_NOTE = "躯干转动、发力顺序、重心移动、随挥等全身协调类问题，目前暂不生成骨架示范，只给文字指导。"
