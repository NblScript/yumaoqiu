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


def read_track(track_csv) -> pd.DataFrame:
    """读取羽毛球轨迹 CSV，兼容 TrackNetV2/V3 的列名（Frame, Visibility, X, Y）和小写列名。"""
    df = pd.read_csv(track_csv)
    cols = {c.lower().strip(): c for c in df.columns}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)  # noqa: E731
    f, v, x, y = pick("frame"), pick("visibility", "visible"), pick("x"), pick("y")
    if None in (x, y):
        raise ValueError("轨迹 CSV 需要包含 X、Y 列（可选 Frame、Visibility）")
    out = pd.DataFrame({"frame": df[f] if f else range(len(df)), "x": df[x].astype(float), "y": df[y].astype(float)})
    out["visible"] = (df[v] > 0) if v else out[["x", "y"]].notna().all(axis=1) & (out["x"] > 0)
    return out.sort_values("frame").reset_index(drop=True)


def landing_from_track(track_csv, calib: CourtCalibration, still_px: float = 2.0) -> np.ndarray | None:
    """估计落点，返回场地坐标 (x, y) 米；找不到返回 None。

    取最后一段连续可见的轨迹：若球落地后仍可见且静止，取开始静止的位置；否则取最后一个可见位置
    （球落地后常被遮挡或出画）。
    """
    df = read_track(track_csv)
    vis = df[df["visible"]]
    if vis.empty:
        return None
    # 最后一段连续可见（允许中间缺 2 帧）
    frames = vis["frame"].to_numpy()
    breaks = np.where(np.diff(frames) > 3)[0]
    run = vis.iloc[(breaks[-1] + 1 if len(breaks) else 0):]
    pts = run[["x", "y"]].to_numpy()
    idx = len(pts) - 1
    if len(pts) >= 4:
        step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        moving = np.where(step > still_px)[0]
        if len(moving) and moving[-1] < len(step) - 2:   # 末尾有 ≥2 帧静止：球已落地
            idx = moving[-1] + 1
    xy = calib.to_court(pts[idx:idx + 1])[0]
    if not (-2 <= xy[0] <= COURT_WIDTH + 2 and -2 <= xy[1] <= HALF_COURT_LENGTH + 3):
        return None                                        # 明显不在场地附近：标定或轨迹有误
    return xy


def landing_depth_ratio(landing_xy_m: np.ndarray | None) -> float:
    """落点深度：离网距离 / 半场长度（1.0 = 底线）。"""
    if landing_xy_m is None:
        return float("nan")
    return float(landing_xy_m[1] / HALF_COURT_LENGTH)
