"""合成的正手击高远球关键点序列（侧面机位）。

用途：在没有真实视频时测试整条分析流程、演示系统、单元测试。
可以按开关注入典型技术缺陷，检验系统能否把它们找出来。
合成数据只是简化的运动学模型，不能代替真实数据做任何结论性验证。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from peskill.core import pose as P
from peskill.core.pose import PoseSequence

FLAWS = {
    "no_turn": "侧身不充分",
    "elbow_low": "引拍时肘部过低",
    "offhand_down": "非持拍手没有上举",
    "contact_behind": "击球点偏后",
    "bent_elbow": "击球时手臂没有伸直",
    "no_follow": "随挥不充分",
    "no_shift": "重心没有前移",
}

# 身体尺寸（米）
TORSO, UPPER, FORE, THIGH, SHIN = 0.50, 0.30, 0.27, 0.45, 0.45


@dataclass
class SynthConfig:
    fps: float = 120.0
    flaws: tuple[str, ...] = ()
    noise_px: float = 1.0
    seed: int = 0
    skill: float = 1.0      # 0~1，越低动作越"散"（用于生成不同水平的学生）


def _keys(t: np.ndarray, times: list[float], values: list[float]) -> np.ndarray:
    return PchipInterpolator(times, values)(np.clip(t, times[0], times[-1]))


def _limb(origin: np.ndarray, ang_deg: np.ndarray, length: float) -> np.ndarray:
    a = np.radians(ang_deg)
    return origin + length * np.stack([np.cos(a), np.sin(a)], -1)


def generate(cfg: SynthConfig = SynthConfig()) -> tuple[PoseSequence, float]:
    """返回 (关键点序列, 合成的落点深度)。"""
    rng = np.random.default_rng(cfg.seed)
    f = set(cfg.flaws)
    jit = lambda s: rng.normal(0, s * (1.2 - cfg.skill))  # noqa: E731  动作随机波动
    dur = 1.6
    t = np.arange(0, dur, 1.0 / cfg.fps)
    tb0, tb1, ta, tc, tf = 0.30, 0.70, 0.90, 1.05, 1.32

    # 髋中点水平位置与高度
    shift = 0.0 if "no_shift" in f else 0.22
    hip_x = _keys(t, [0, tb0, ta, tc, tf, dur], [0, 0, -0.10, -0.06, -0.10 + shift, -0.10 + shift])
    hip_y = np.full_like(t, 0.95)
    hip = np.stack([hip_x, hip_y], -1)

    # 躯干前后倾（度，90 为竖直）
    if "chain_wrong" in f:
        lean = _keys(t, [0, ta, tc, tc + 0.10, dur], [88, 100, 99, 84, 84])
    else:
        lean = _keys(t, [0, ta, ta + 0.07, tc, tf, dur], [88, 100, 92, 86, 80, 84])
    shoulder_mid = _limb(hip, lean, TORSO)

    # 侧身角（度）：决定两肩在画面中的前后分开程度
    turn_max = 25.0 if "no_turn" in f else 80.0 + jit(5)
    turn = _keys(t, [0, tb0, tb1, ta, tc, tf, dur], [20, 20, turn_max, turn_max, 15, -10, -10])
    half_w = 0.18 * np.sin(np.radians(np.clip(turn, -90, 90)))
    l_sh = shoulder_mid + np.stack([half_w, np.zeros_like(t)], -1)
    r_sh = shoulder_mid - np.stack([half_w, np.zeros_like(t)], -1)

    # 持拍臂：上臂方向角（度，0 指向球网，90 竖直向上，顺时针为负，取连续值）
    # 与肘部屈曲角 flex（前臂相对上臂的转角，0 为伸直）。整段挥拍上臂顺时针连续转动：
    # 下垂 → 向后 → 向上 → 向前 → 向下。
    up_b = -145.0 if "elbow_low" in f else -188.0 + jit(4)
    up_c = -232.0 if "contact_behind" in f else -276.0 + jit(3)
    fl_c = 60.0 if "bent_elbow" in f else 0.0 + abs(jit(3))
    up_f, fl_f = (-305.0, -25.0) if "no_follow" in f else (-405.0, -35.0)
    tm = ta + 0.09
    if "chain_wrong" in f:   # 前臂先甩直、上臂后到
        up_m, fl_m = up_b - 25.0, 8.0
    else:                    # 正确：上臂先到位，前臂最后加速
        up_m, fl_m = up_c + 22.0, 75.0
    times = [0, tb0, tb1, ta, ta + 0.02, tm, tc, tf, dur]
    upper_ang = _keys(t, times, [-70, -70, up_b, up_b - 20, up_b - 21, up_m, up_c, up_f, up_f - 1])
    flex = _keys(t, times, [40, 40, -82, 98, 98, fl_m, fl_c, fl_f, fl_f])
    fore_ang = upper_ang + flex
    r_el = _limb(r_sh, upper_ang, UPPER)
    r_wr = _limb(r_el, fore_ang, FORE)

    # 非持拍臂
    off = -95.0 if "offhand_down" in f else 75.0 + jit(5)
    l_up = _keys(t, [0, tb0, tb1, ta, tc, tf, dur], [-80, -80, off, off, 20, -60, -60])
    l_fo = _keys(t, [0, tb0, tb1, ta, tc, tf, dur], [-60, -60, off + 5, off + 5, -30, 160, 160])
    l_el = _limb(l_sh, l_up, UPPER)
    l_wr = _limb(l_el, l_fo, FORE)

    # 下肢：左脚在前、右脚在后；击球后右脚跟进
    back_x = _keys(t, [0, tc, tf, dur], [-0.32, -0.32, -0.32 + 1.5 * shift, -0.32 + 1.5 * shift])
    l_an = np.stack([np.full_like(t, 0.30), np.full_like(t, 0.08)], -1)
    r_an = np.stack([back_x, np.full_like(t, 0.08)], -1)
    l_hip = hip + np.array([0.04, 0]); r_hip = hip - np.array([0.04, 0])
    l_kn = (l_hip + l_an) / 2 + np.array([0.06, 0]); r_kn = (r_hip + r_an) / 2 + np.array([0.04, 0])

    pts = np.zeros((len(t), P.NUM_LANDMARKS, 2))
    head = shoulder_mid + np.array([0.05, 0.22])
    for j in range(11):
        pts[:, j] = head
    pts[:, P.L_EAR] = head + np.array([-0.03, 0.0]); pts[:, P.R_EAR] = head + np.array([-0.05, 0.0])
    pts[:, P.L_SHOULDER], pts[:, P.R_SHOULDER] = l_sh, r_sh
    pts[:, P.L_ELBOW], pts[:, P.R_ELBOW] = l_el, r_el
    pts[:, P.L_WRIST], pts[:, P.R_WRIST] = l_wr, r_wr
    for j, w in ((P.L_PINKY, l_wr), (P.L_INDEX, l_wr), (P.L_THUMB, l_wr),
                 (P.R_PINKY, r_wr), (P.R_INDEX, r_wr), (P.R_THUMB, r_wr)):
        pts[:, j] = w
    pts[:, P.L_HIP], pts[:, P.R_HIP] = l_hip, r_hip
    pts[:, P.L_KNEE], pts[:, P.R_KNEE] = l_kn, r_kn
    pts[:, P.L_ANKLE], pts[:, P.R_ANKLE] = l_an, r_an
    pts[:, P.L_HEEL], pts[:, P.R_HEEL] = l_an - [0.05, 0.05], r_an - [0.05, 0.05]
    pts[:, P.L_FOOT], pts[:, P.R_FOOT] = l_an + [0.13, -0.06], r_an + [0.13, -0.06]

    W, H, scale = 1080, 1920, 420.0
    px = 540 + pts[..., 0] * scale + rng.normal(0, cfg.noise_px, pts.shape[:2])
    py = 1750 - pts[..., 1] * scale + rng.normal(0, cfg.noise_px, pts.shape[:2])
    image = np.stack([px / W, py / H, np.full(px.shape, 0.98)], -1)
    seq = PoseSequence(image, cfg.fps, W, H, "side", "right", meta={"synthetic": True, "flaws": list(cfg.flaws)})

    depth = 0.93 + jit(0.02)
    penalty = {"contact_behind": 0.12, "elbow_low": 0.06, "bent_elbow": 0.07, "no_turn": 0.05,
               "no_shift": 0.04, "chain_wrong": 0.08, "no_follow": 0.02, "offhand_down": 0.02}
    depth -= sum(penalty.get(x, 0) for x in f) + 0.15 * (1 - cfg.skill)
    return seq, float(np.clip(depth, 0.3, 1.0))
