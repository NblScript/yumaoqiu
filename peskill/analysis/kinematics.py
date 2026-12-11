"""运动学辅助量：身体尺度、关节角、速度、朝网方向等。

约定：已统一为右手持拍；坐标为像素、y 轴向上。
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from peskill.core import pose as P
from peskill.core.pose import PoseSequence


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """以 b 为顶点的夹角（度），输入形状 (..., 2)。"""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def segment_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """从 a 指向 b 的线段方向角（度，展开为连续值）。"""
    d = b - a
    return np.degrees(np.unwrap(np.arctan2(d[..., 1], d[..., 0])))


class Kinematics:
    def __init__(self, seq: PoseSequence, net_direction: int | None = None):
        self.seq = seq
        self.xy = seq.xy()
        self.fps = seq.fps
        self._net_direction = net_direction

    # ---- 关键点快捷访问 ----
    def p(self, j: int) -> np.ndarray:
        return self.xy[:, j]

    @cached_property
    def mid_shoulder(self) -> np.ndarray:
        return (self.p(P.L_SHOULDER) + self.p(P.R_SHOULDER)) / 2

    @cached_property
    def mid_hip(self) -> np.ndarray:
        return (self.p(P.L_HIP) + self.p(P.R_HIP)) / 2

    # ---- 身体尺度（用于归一化，消除身高与拍摄距离差异） ----
    @cached_property
    def torso(self) -> float:
        return float(np.nanmedian(np.linalg.norm(self.mid_shoulder - self.mid_hip, axis=-1)))

    @cached_property
    def arm_length(self) -> float:
        up = np.linalg.norm(self.p(P.R_ELBOW) - self.p(P.R_SHOULDER), axis=-1)
        fo = np.linalg.norm(self.p(P.R_WRIST) - self.p(P.R_ELBOW), axis=-1)
        return float(np.nanmedian(up + fo))

    # ---- 速度 ----
    def speed(self, j: int) -> np.ndarray:
        """关键点速度，单位：躯干长度/秒。"""
        v = np.gradient(self.p(j), axis=0) * self.fps
        return np.linalg.norm(v, axis=-1) / self.torso

    def angular_velocity(self, angle_deg: np.ndarray) -> np.ndarray:
        return np.gradient(angle_deg) * self.fps

    @cached_property
    def wrist_speed(self) -> np.ndarray:
        return self.speed(P.R_WRIST)

    def racket_head_speed(self) -> np.ndarray | None:
        r = self.seq.racket
        if r is None or np.nanmean(r[:, 1, 2]) < 0.3:
            return None
        head = np.stack([r[:, 1, 0] * self.seq.width, -r[:, 1, 1] * self.seq.height], axis=-1)
        v = np.gradient(head, axis=0) * self.fps
        return np.linalg.norm(v, axis=-1) / self.torso

    # ---- 朝网方向（侧面机位下，网在画面左边为 -1，右边为 +1） ----
    @cached_property
    def net_direction(self) -> int:
        if self._net_direction in (-1, 1):
            return int(self._net_direction)
        # 用前脚（左脚）脚尖相对脚跟的方向估计
        n = max(3, self.seq.n_frames // 5)
        d = self.p(P.L_FOOT)[:n, 0] - self.p(P.L_HEEL)[:n, 0]
        s = np.sign(np.nanmean(d))
        return int(s) if s != 0 else 1
