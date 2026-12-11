"""人体关键点序列的数据结构。

采用 MediaPipe Pose 的 33 点定义。内部统一用"图像像素坐标、y 轴向上"的
二维坐标做分析，同时保留 MediaPipe 输出的三维世界坐标（可选）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---- MediaPipe Pose 33 点索引 ----
NOSE = 0
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32
NUM_LANDMARKS = 33

# 左右成对的点，用于镜像（左手持拍者统一转换为右手）
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]

# 画骨架用的连线
SKELETON_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (15, 19), (16, 20), (0, 11), (0, 12),
]


@dataclass
class PoseSequence:
    """一段动作的关键点序列。

    image: (T, 33, 3) 归一化图像坐标 x、y（0~1，y 向下）与可见度。
    world: (T, 33, 3) MediaPipe 世界坐标（米，以髋部中心为原点），可为 None。
    """

    image: np.ndarray
    fps: float
    width: int = 1080
    height: int = 1920
    view: str = "side"            # side（持拍侧侧面）或 back（身后）
    handedness: str = "right"     # 持拍手
    world: np.ndarray | None = None
    racket: np.ndarray | None = None   # (T, 2, 3)：拍柄、拍头的归一化坐标与置信度
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.image = np.asarray(self.image, dtype=np.float64)
        if self.image.ndim != 3 or self.image.shape[1:] != (NUM_LANDMARKS, 3):
            raise ValueError(f"image 形状应为 (T, 33, 3)，实际为 {self.image.shape}")

    # ---------- 基本属性 ----------
    @property
    def n_frames(self) -> int:
        return self.image.shape[0]

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    def xy(self) -> np.ndarray:
        """返回像素坐标、y 轴向上的二维坐标 (T, 33, 2)。"""
        out = np.empty((self.n_frames, NUM_LANDMARKS, 2))
        out[..., 0] = self.image[..., 0] * self.width
        out[..., 1] = -self.image[..., 1] * self.height
        return out

    def visibility(self) -> np.ndarray:
        return self.image[..., 2]

    # ---------- 变换 ----------
    def mirrored(self) -> "PoseSequence":
        """左右镜像：交换左右关键点并翻转 x，用于把左手持拍者转换为右手。"""
        img = self.image.copy()
        img[..., 0] = 1.0 - img[..., 0]
        for a, b in MIRROR_PAIRS:
            img[:, [a, b]] = img[:, [b, a]]
        world = None
        if self.world is not None:
            world = self.world.copy()
            world[..., 0] = -world[..., 0]
            for a, b in MIRROR_PAIRS:
                world[:, [a, b]] = world[:, [b, a]]
        racket = None
        if self.racket is not None:
            racket = self.racket.copy()
            racket[..., 0] = 1.0 - racket[..., 0]
        hand = "right" if self.handedness == "left" else "left"
        return PoseSequence(img, self.fps, self.width, self.height, self.view, hand, world, racket,
                            dict(self.meta, mirrored=True))

    def as_right_handed(self) -> "PoseSequence":
        return self.mirrored() if self.handedness == "left" else self

    def slice(self, start: int, stop: int) -> "PoseSequence":
        return PoseSequence(self.image[start:stop], self.fps, self.width, self.height, self.view,
                            self.handedness,
                            None if self.world is None else self.world[start:stop],
                            None if self.racket is None else self.racket[start:stop], dict(self.meta))

    # ---------- 读写 ----------
    def save(self, path: str | Path) -> None:
        arrays = {"image": self.image, "fps": self.fps, "width": self.width, "height": self.height,
                  "view": self.view, "handedness": self.handedness}
        if self.world is not None:
            arrays["world"] = self.world
        if self.racket is not None:
            arrays["racket"] = self.racket
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "PoseSequence":
        d = np.load(path, allow_pickle=False)
        return cls(
            image=d["image"], fps=float(d["fps"]), width=int(d["width"]), height=int(d["height"]),
            view=str(d["view"]), handedness=str(d["handedness"]),
            world=d["world"] if "world" in d else None,
            racket=d["racket"] if "racket" in d else None,
            meta={"source": str(path)},
        )
