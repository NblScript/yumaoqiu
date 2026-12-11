"""场地标定与落点计算。

用拍摄画面中场地的 4 个角点求单应矩阵，把图像坐标换算成场地坐标（米）。
羽毛球轨迹可来自 TrackNet 系列模型的输出（CSV：frame, visible, x, y），
v0.1 也支持直接输入人工测量的落点。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

# 羽毛球场：双打宽 6.10 m，全长 13.40 m，半场长 6.70 m
COURT_WIDTH = 6.10
HALF_COURT_LENGTH = 6.70


@dataclass
class CourtCalibration:
    """image_corners：图像中对方半场的 4 个角点（像素），顺序为
    网左、网右、底线右、底线左。对应场地坐标（x 横向，y 为离网距离）。"""

    image_corners: np.ndarray

    def __post_init__(self) -> None:
        src = np.asarray(self.image_corners, dtype=np.float32).reshape(4, 2)
        dst = np.array([[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, HALF_COURT_LENGTH],
                        [0, HALF_COURT_LENGTH]], dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(src, dst)

    def to_court(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)


def landing_from_track(track_csv: str, calib: CourtCalibration) -> np.ndarray | None:
    """取最后一个可见的球位置作为落点（近似）。返回场地坐标 (x, y) 米。"""
    df = pd.read_csv(track_csv)
    vis = df[df["visible"] > 0]
    if vis.empty:
        return None
    last = vis.iloc[-1]
    return calib.to_court(np.array([[last["x"], last["y"]]]))[0]


def landing_depth_ratio(landing_xy_m: np.ndarray | None) -> float:
    """落点深度：离网距离 / 半场长度（1.0 = 底线）。"""
    if landing_xy_m is None:
        return float("nan")
    return float(landing_xy_m[1] / HALF_COURT_LENGTH)
