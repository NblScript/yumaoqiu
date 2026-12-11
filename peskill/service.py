"""完整的一次分析流程（API、命令行、Web 界面共用）。

输入：侧面机位视频或关键点文件（.npz），可选身后机位。
输出：诊断报告（JSON + 文字）、“理想自我”对比视频、原视频骨架叠加视频、问题画面截图。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from peskill.analysis.metrics import Context
from peskill.analysis.quality import QualityItem
from peskill.analysis.standards import load_standard
from peskill.core.pose import PoseSequence
from peskill.feedback.ideal_self import UNSUPPORTED_NOTE, make_ideal
from peskill.feedback.render import render_comparison, render_keyframe, render_overlay
from peskill.feedback.report import render_text
from peskill.pipeline import NoStrokeError, analyze, analyze_clip  # noqa: F401  (NoStrokeError 供调用方捕获)

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".m4v", ".mkv", ".webm"}
Progress = Callable[[float, str], None]


@dataclass
class AnalysisRequest:
    side: Path
    back: Path | None = None
    stroke: str = "forehand_clear"
    handedness: str = "right"
    landing_depth: float | None = None
    capture_fps: float | None = None          # 慢动作视频的真实拍摄帧率
    pose_model: str = "full"                  # lite/full/heavy 或 .task 文件路径
    weights: dict[str, float] | None = None   # 已启用的校准权重（指标编号 → 权重）
    shuttle_track: Path | None = None         # 羽毛球轨迹 CSV（TrackNet 输出），配合场地角点自动算落点
    court_corners: list | None = None         # 轨迹所在画面中对方半场 4 个角点：网左、网右、底线右、底线左
    racket_model: str | None = None           # 球拍关键点模型权重（YOLO-Pose），有则测前臂旋内
    render_media: bool = True


@dataclass
class AnalysisResult:
    report: dict
    media: dict[str, str] = field(default_factory=dict)   # 名称 → 文件路径
    ideal_total: float | None = None
    corrections: list[str] = field(default_factory=list)


def _noop(p: float, msg: str) -> None:
    pass


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


def load_sequence(path: str | Path, view: str, handedness: str, pose_model: str, capture_fps: float | None,
                  on_progress: Callable[[float], None] | None = None) -> PoseSequence:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.suffix.lower() == ".npz":
        seq = PoseSequence.load(path)
        seq.view, seq.handedness = view, handedness
        if capture_fps:
            seq.fps = float(capture_fps)
        return seq
    if not is_video(path):
        raise ValueError(f"不支持的文件类型：{path.suffix}（支持视频或 .npz 关键点文件）")
    from peskill.models import ensure_pose_model
    from peskill.perception.pose_mediapipe import extract_pose
    model = pose_model if Path(pose_model).exists() else ensure_pose_model(pose_model)
    return extract_pose(path, model, view, handedness, capture_fps=capture_fps, on_progress=on_progress)


def run(req: AnalysisRequest, out_dir: str | Path, progress: Progress = _noop) -> AnalysisResult:
    req.side = Path(req.side)
    req.back = Path(req.back) if req.back else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    progress(0.02, "识别侧面视频中的人体关键点")
    side = load_sequence(req.side, "side", req.handedness, req.pose_model, req.capture_fps,
                         lambda p: progress(0.02 + 0.55 * p, "识别侧面视频中的人体关键点"))
    back = None
    if req.back is not None:
        progress(0.57, "识别身后视频中的人体关键点")
        back = load_sequence(req.back, "back", req.handedness, req.pose_model, req.capture_fps,
                             lambda p: progress(0.57 + 0.2 * p, "识别身后视频中的人体关键点"))
    side.save(out / "pose_side.npz")

    extra: list[QualityItem] = []
    landing, landing_src = req.landing_depth, ("manual" if req.landing_depth is not None else None)
    if landing is None and req.shuttle_track and req.court_corners:
        from peskill.perception.court import CourtCalibration, landing_depth_ratio, landing_from_track
        xy = landing_from_track(req.shuttle_track, CourtCalibration(np.asarray(req.court_corners, float)))
        if xy is None:
            extra.append(QualityItem("NO_LANDING", "info", "没能从羽毛球轨迹中确定落点，本次不评落点深度。",
                                     "请检查场地角点的顺序（网左、网右、底线右、底线左）以及轨迹是否覆盖到落地。"))
        else:
            landing, landing_src = landing_depth_ratio(xy), "track"
    if req.racket_model and is_video(req.side):
        from peskill.perception.racket import detect_racket
        progress(0.76, "识别球拍")
        try:
            r = detect_racket(req.side, req.racket_model)
        except ImportError:
            r = None
            extra.append(QualityItem("RACKET_UNAVAILABLE", "info", "已配置球拍模型，但服务器没有安装 ultralytics，本次不测前臂旋内。"))
        if r is not None:
            n = side.n_frames
            pad = np.full((max(0, n - len(r)), 2, 3), np.nan)
            side = replace(side, racket=np.concatenate([r[:n], pad]) if len(r) < n else r[:n])

    progress(0.78, "检测击球并计算技术指标")
    standard = load_standard(req.stroke)
    if req.weights:
        standard = standard.with_weights(req.weights)
    clip = analyze_clip(side, standard, Context(landing_depth=landing), back=back,
                        fps_given=req.capture_fps is not None)
    clip.quality += extra
    an, seg = clip.main_analysis, clip.main_segment
    side = replace(side, handedness=clip.handedness)
    report = clip.report()
    report["calibrated_weights"] = bool(req.weights)
    report["input"] = {"side": req.side.name, "back": req.back.name if req.back else None,
                       "capture_fps": clip.fps, "capture_fps_assumed": clip.fps_assumed,
                       "file_fps": clip.file_fps, "handedness": clip.handedness,
                       "handedness_requested": req.handedness,
                       "landing_depth": None if landing is None or len(clip.strokes) > 1 else round(float(landing), 3),
                       "landing_source": landing_src if len(clip.strokes) == 1 else None,
                       "racket": side.racket is not None}
    result = AnalysisResult(report)

    if req.render_media:
        progress(0.82, "生成“理想自我”示范")
        ideal, cors = make_ideal(an)
        result.corrections = [c.name for c in cors]
        if cors:
            hl = {j for c in cors for j in c.joints}
            result.media["ideal_self"] = str(render_comparison(an.seq, ideal, out / "ideal_self.mp4", an.phases, hl))
            after = analyze(ideal, an.standard, Context(landing_depth=None), phases=an.phases).to_dict()
            result.ideal_total = after["total"]
        video = req.side if is_video(req.side) else None
        if video is not None:
            progress(0.9, "生成骨架叠加视频")
            ev = {i["evidence_frame"]: i["name"] for i in report["issues"][:3] if i["evidence_frame"] is not None}
            abs_phases = replace(an.phases, **{k: v + seg.start for k, v in an.phases.to_dict().items()})
            result.media["overlay"] = str(render_overlay(video, side, out / "overlay.mp4", abs_phases, ev))
        progress(0.95, "截取问题画面")
        for k, it in enumerate(report["issues"][:3], 1):
            if it["evidence_frame"] is None:
                continue
            if video is not None:
                img = render_keyframe(side, it["evidence_frame"], it["id"], video)
            else:
                img = render_keyframe(an.seq, it["evidence_frame"] - seg.start, it["id"], None)
            p = out / f"keyframe_{k}.jpg"
            cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            result.media[f"keyframe_{k}"] = str(p)

    note = None
    if req.render_media and not result.corrections:
        note = ("本次没有需要修正的单关节问题，未生成示范视频。" if not report["issues"]
                else UNSUPPORTED_NOTE)
    report["ideal_self"] = {"total_after": result.ideal_total, "corrections": result.corrections, "note": note}
    report["media"] = {k: Path(v).name for k, v in result.media.items()}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.txt").write_text(render_text(report), encoding="utf-8")
    progress(1.0, "完成")
    return result
