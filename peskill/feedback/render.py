"""视频渲染：骨架叠加、阶段标注、“理想自我”并排对比。"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from peskill.core.pose import SKELETON_EDGES, PoseSequence

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]
INK = (40, 40, 40)
EDGE = (120, 120, 120)
ACCENT = (8, 160, 227)       # BGR，羽毛黄 #E3A008
GOOD = (80, 170, 60)


def _font(size: int):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return None


def put_text(img: np.ndarray, text: str, org: tuple[int, int], size: int = 28, color=INK) -> np.ndarray:
    """支持中文的文字绘制；没有中文字体时退化为 OpenCV 英文字体。"""
    font = _font(size)
    if font is None:
        cv2.putText(img, text.encode("ascii", "ignore").decode(), (org[0], org[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, color, 2, cv2.LINE_AA)
        return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(org, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_skeleton(img: np.ndarray, pts: np.ndarray, color=EDGE, highlight: set[int] | None = None,
                  thickness: int = 4) -> None:
    highlight = highlight or set()
    for a, b in SKELETON_EDGES:
        pa, pb = pts[a], pts[b]
        if np.isnan(pa).any() or np.isnan(pb).any():
            continue
        c = ACCENT if (a in highlight or b in highlight) else color
        cv2.line(img, tuple(int(v) for v in pa), tuple(int(v) for v in pb), c, thickness, cv2.LINE_AA)
    for j, p in enumerate(pts):
        if not np.isnan(p).any() and j >= 11:
            cv2.circle(img, tuple(int(v) for v in p), thickness + 1, ACCENT if j in highlight else INK, -1, cv2.LINE_AA)


def _to_px(seqs: list[PoseSequence], w: int, h: int) -> list[np.ndarray]:
    """把多段归一化坐标用同一套缩放映射到 w×h 画布（保持比例、居中、留边）。"""
    allpx = []
    for seq in seqs:
        px = np.empty(seq.image.shape[:2] + (2,))
        px[..., 0] = seq.image[..., 0] * seq.width
        px[..., 1] = seq.image[..., 1] * seq.height
        allpx.append(px)
    cat = np.concatenate([p.reshape(-1, 2) for p in allpx])
    cat = cat[~np.isnan(cat).any(-1)]
    (x0, y0), (x1, y1) = cat.min(0), cat.max(0)
    s = 0.8 * min(w / max(x1 - x0, 1e-6), h / max(y1 - y0, 1e-6))
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    return [(p - c) * s + np.array([w / 2, h / 2 + 20]) for p in allpx]


def _writer(path: Path, fps: float, size: tuple[int, int]):
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def _to_h264(path: Path) -> Path:
    """转码为浏览器可播放的 H.264（有 ffmpeg 时）。"""
    if shutil.which("ffmpeg") is None:
        return path
    out = path.with_name(path.stem + "_h264.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)])
    if r.returncode == 0:
        out.replace(path)
    return path


def render_comparison(original: PoseSequence, ideal: PoseSequence, out_path: str | Path, phases=None,
                      highlight: set[int] | None = None, playback_fps: float = 30.0,
                      panel: tuple[int, int] = (480, 720)) -> Path:
    """左：学生本人动作；右：“理想自我”。按 playback_fps 慢放（高帧率视频即为慢动作）。"""
    out_path = Path(out_path)
    w, h = panel
    a, b = _to_px([original, ideal], w, h)  # 同一套缩放，保证左右两边身材一致
    vw = _writer(out_path, playback_fps, (2 * w, h))
    names = phases.ranges() if phases is not None else {}
    label = {"preparation": "准备", "backswing": "引拍", "acceleration": "挥拍加速", "contact": "击球",
             "follow_through": "随挥"}
    for t in range(original.n_frames):
        canvas = np.full((h, 2 * w, 3), 250, np.uint8)
        cv2.line(canvas, (w, 0), (w, h), (220, 220, 220), 2)
        draw_skeleton(canvas[:, :w], a[t])
        moved = {j for j in (highlight or set()) if np.linalg.norm(a[t, j] - b[t, j]) > 2.0}
        draw_skeleton(canvas[:, w:], b[t], highlight=moved)
        canvas = put_text(canvas, "我的动作", (20, 16), 30)
        canvas = put_text(canvas, "理想的我", (w + 20, 16), 30, ACCENT)
        cur = next((label[k] for k, (s, e) in names.items() if s <= t < e), "")
        canvas = put_text(canvas, f"{cur}  第{t}帧", (20, h - 50), 24, (110, 110, 110))
        vw.write(canvas)
    vw.release()
    return _to_h264(out_path)


def render_overlay(video_path: str | Path, seq: PoseSequence, out_path: str | Path, phases=None,
                   evidence: dict[int, str] | None = None) -> Path:
    """在原视频上叠加骨架、阶段名称与问题提示。seq 需为未镜像的原始序列。"""
    out_path = Path(out_path)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or seq.fps
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = _writer(out_path, min(fps, 30.0), (w, h))
    pts = np.stack([seq.image[..., 0] * w, seq.image[..., 1] * h], -1)
    evidence = evidence or {}
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok or t >= seq.n_frames:
            break
        draw_skeleton(frame, pts[t], color=(255, 255, 255), thickness=max(2, w // 300))
        msg = [m for f, m in evidence.items() if abs(f - t) <= int(0.05 * fps)]
        if msg:
            frame = put_text(frame, "；".join(msg), (20, 20), max(24, w // 30), ACCENT)
        vw.write(frame)
        t += 1
    cap.release()
    vw.release()
    return _to_h264(out_path)


# 指标 → 相关关键点（关键帧截图中高亮）
INDICATOR_JOINTS = {
    "trunk_turn": {11, 12, 23, 24}, "elbow_height": {12, 14}, "offhand_raise": {11, 13, 15},
    "weight_back": {23, 24, 27, 28}, "kinetic_chain": {12, 14, 16, 23, 24}, "forearm_pronation": {14, 16},
    "accel_duration": {14, 16}, "contact_arm_angle": {12, 14, 16}, "contact_front": {12, 16},
    "elbow_extension": {12, 14, 16}, "contact_below_waist": {16, 23, 24}, "follow_drop": {14, 16},
    "follow_up": {14, 16}, "weight_shift": {23, 24, 27, 28},
}


def render_keyframe(seq: PoseSequence, frame: int, indicator: str | None = None,
                    video_path: str | Path | None = None, max_side: int = 640) -> np.ndarray:
    """返回某一帧的 RGB 图像：有原视频时在画面上叠加骨架，否则画在空白画布上；相关部位高亮。"""
    from peskill.core.pose import MIRROR_PAIRS
    hl = set(INDICATOR_JOINTS.get(indicator or "", set()))
    if seq.handedness == "left":  # 分析在右手坐标下进行，原始画面需换回左侧关键点
        m = {a: b for a, b in MIRROR_PAIRS} | {b: a for a, b in MIRROR_PAIRS}
        hl = {m.get(j, j) for j in hl}
    frame = int(np.clip(frame, 0, seq.n_frames - 1))
    img = None
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            img = None
    if img is not None:
        h, w = img.shape[:2]
        pts = np.stack([seq.image[frame, :, 0] * w, seq.image[frame, :, 1] * h], -1)
        draw_skeleton(img, pts, color=(255, 255, 255), highlight=hl, thickness=max(2, w // 260))
    else:
        w, h = 420, 560
        img = np.full((h, w, 3), 250, np.uint8)
        pts = _to_px([seq], w, h)[0][frame]
        draw_skeleton(img, pts, highlight=hl)
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
