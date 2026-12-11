"""球拍关键点（拍柄端、拍头端）识别。

v0.1 提供接口与基于 YOLO-Pose 的推理封装；权重需用 RacketVision 等公开数据或
自采数据训练（见 docs/训练球拍关键点模型.md）。没有权重时返回 None，依赖球拍的
指标会被标记为"不可测"而不参与评分。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def detect_racket(video_path: str | Path, weights: str | Path | None) -> np.ndarray | None:
    """返回 (T, 2, 3)：每帧拍柄端、拍头端的归一化 x、y 与置信度。"""
    if weights is None or not Path(weights).exists():
        return None
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover
        raise ImportError("需要安装 ultralytics：pip install 'peskill[racket]'") from e

    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = model(frame, verbose=False)[0]
        out = np.full((2, 3), np.nan)
        out[:, 2] = 0.0
        if res.keypoints is not None and len(res.keypoints) > 0:
            best = int(np.argmax(res.boxes.conf.cpu().numpy()))
            kp = res.keypoints.data[best].cpu().numpy()  # (K, 3)
            for k in range(min(2, kp.shape[0])):
                out[k] = (kp[k, 0] / w, kp[k, 1] / h, kp[k, 2])
        rows.append(out)
    cap.release()
    return np.stack(rows) if rows else None
