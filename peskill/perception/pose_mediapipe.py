"""用 MediaPipe Pose Landmarker 从视频中提取 33 个人体关键点。

模型文件需要单独下载（见 scripts/download_models.sh），默认路径为
models/pose_landmarker_heavy.task。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from peskill.core.pose import NUM_LANDMARKS, PoseSequence

DEFAULT_MODEL = Path("models/pose_landmarker_heavy.task")


def extract_pose(video_path: str | Path, model_path: str | Path = DEFAULT_MODEL, view: str = "side",
                 handedness: str = "right", max_frames: int | None = None, capture_fps: float | None = None,
                 on_progress: Callable[[float], None] | None = None) -> PoseSequence:
    """逐帧运行 Pose Landmarker（VIDEO 模式，带帧间跟踪），返回 PoseSequence。

    没检测到人的帧，关键点记为 NaN、可见度记为 0，后续预处理会插值补齐。
    capture_fps：实际拍摄帧率。手机导出的慢动作视频常把 240 帧/秒的画面按 30 帧/秒播放，
    文件里记录的帧率并不是拍摄帧率；这时应传入真实拍摄帧率，否则所有时间类指标都会偏大。
    on_progress：进度回调，参数为 0~1。
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as e:  # pragma: no cover - 依赖缺失时给出明确提示
        raise ImportError("需要安装 mediapipe：pip install 'peskill[pose]'") from e

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型文件 {model_path}，请先运行 scripts/download_models.sh")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"无法打开视频：{video_path}")
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = float(capture_fps) if capture_fps else file_fps
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames is not None and total:
        total = min(total, max_frames)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    image_rows, world_rows = [], []
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames is not None and idx >= max_frames):
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round(idx * 1000.0 / file_fps))  # 时间戳只需单调递增
            result = landmarker.detect_for_video(mp_image, ts_ms)
            img = np.full((NUM_LANDMARKS, 3), np.nan)
            wld = np.full((NUM_LANDMARKS, 3), np.nan)
            img[:, 2] = 0.0
            if result.pose_landmarks:
                for j, lm in enumerate(result.pose_landmarks[0]):
                    img[j] = (lm.x, lm.y, lm.visibility if lm.visibility is not None else 1.0)
                for j, lm in enumerate(result.pose_world_landmarks[0]):
                    wld[j] = (lm.x, lm.y, lm.z)
            image_rows.append(img)
            world_rows.append(wld)
            idx += 1
            if on_progress is not None and total and idx % 10 == 0:
                on_progress(min(idx / total, 1.0))
    cap.release()
    if not image_rows:
        raise ValueError(f"视频中没有读到任何帧：{video_path}")
    return PoseSequence(np.stack(image_rows), fps, width, height, view, handedness,
                        world=np.stack(world_rows),
                        meta={"source": str(video_path), "file_fps": file_fps, "capture_fps": fps})
