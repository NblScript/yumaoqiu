"""预处理：补齐缺失点、平滑滤波、统一为右手持拍。"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from peskill.core.pose import PoseSequence

MIN_VISIBILITY = 0.3


def _interp_nan(arr: np.ndarray) -> np.ndarray:
    """对一维序列的 NaN 做线性插值，两端保持最近值。"""
    out = arr.copy()
    bad = np.isnan(out)
    if bad.all():
        return out
    idx = np.arange(len(out))
    out[bad] = np.interp(idx[bad], idx[~bad], out[~bad])
    return out


def clean(seq: PoseSequence, smooth_seconds: float = 0.05) -> PoseSequence:
    """去掉低可见度点并插值，再做 Savitzky-Golay 平滑；最后统一为右手持拍。

    smooth_seconds：平滑窗口长度（秒）。高帧率视频窗口帧数更多，平滑更充分；
    窗口不宜过大，否则会削平击球瞬间的速度峰值。
    """
    img = seq.image.copy()
    low = img[..., 2] < MIN_VISIBILITY
    img[..., 0][low] = np.nan
    img[..., 1][low] = np.nan
    for j in range(img.shape[1]):
        for c in range(2):
            img[:, j, c] = _interp_nan(img[:, j, c])

    win = int(round(smooth_seconds * seq.fps)) | 1  # 取奇数
    win = max(5, win)
    if seq.n_frames > win:
        for j in range(img.shape[1]):
            for c in range(2):
                col = img[:, j, c]
                if not np.isnan(col).any():
                    img[:, j, c] = savgol_filter(col, win, polyorder=2)

    cleaned = PoseSequence(img, seq.fps, seq.width, seq.height, seq.view, seq.handedness,
                           seq.world, seq.racket, dict(seq.meta, cleaned=True))
    return cleaned.as_right_handed()
