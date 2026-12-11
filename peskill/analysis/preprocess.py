"""预处理：补齐缺失点、平滑滤波、统一为右手持拍。"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from peskill.core.pose import PoseSequence

MIN_VISIBILITY = 0.3

# 左右成组交换检查的肢体（MediaPipe 在侧面视角下偶尔会把远侧、近侧肢体标反几帧）
LIMB_GROUPS = [
    [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],   # 手臂（肩、肘、腕、手指）
    [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)],             # 腿（髋、膝、踝、脚跟、脚尖）
]


def fix_lr_swaps(img: np.ndarray, min_jump: float = 0.03, ratio: float = 0.5) -> tuple[np.ndarray, int]:
    """按时间连续性修正左右标反的帧：若把左右对调后与上一帧的距离明显更小，就对调。

    img：(T, 33, 3) 归一化坐标；min_jump：保持不变时的位移总和至少达到该值（画面比例）才考虑对调，
    避免两侧肢体重叠（距离都很小）时来回对调。返回修正后的数组和对调的次数。
    """
    out = img.copy()
    swaps = 0
    for group in LIMB_GROUPS:
        L = [a for a, _ in group]
        R = [b for _, b in group]
        prev = None
        for t in range(len(out)):
            cur = out[t, :, :2]
            if np.isnan(cur[L + R]).any():
                continue
            if prev is not None:
                keep = np.linalg.norm(cur[L] - prev[L], axis=1).sum() + np.linalg.norm(cur[R] - prev[R], axis=1).sum()
                swap = np.linalg.norm(cur[L] - prev[R], axis=1).sum() + np.linalg.norm(cur[R] - prev[L], axis=1).sum()
                if keep > min_jump and swap < ratio * keep:
                    out[t, L + R] = out[t, R + L]
                    swaps += 1
            prev = out[t, :, :2].copy()
    return out, swaps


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
    img, swaps = fix_lr_swaps(seq.image)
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
                           seq.world, seq.racket, dict(seq.meta, cleaned=True, lr_swaps_fixed=swaps))
    return cleaned.as_right_handed()
