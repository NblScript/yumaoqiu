"""MultiSenseBadminton 公开数据集接入。

数据集：Seong et al., Scientific Data 2024；下载地址 https://doi.org/10.6084/m9.figshare.c.6725706.v1
包含 25 名球员的正手高远球与反手平抽，三名教练评定的水平等级、落点、击球位置等标注，
以及正面、侧面视频（30 帧/秒）和全身惯性动作捕捉数据。使用前请到 figshare 页面确认许可证。

本模块负责：
1. 读取标注表（Annotation Data Classification.xlsx），整理出每次正手高远球的片段与标签；
2. 从视频中截取片段、提取关键点并跑本系统的评分，输出"系统评分 vs 教练等级"对照表，
   用于在公开数据上做评分模型的初步验证与权重校准。

注意：标注时间与视频时间的对齐方式需要在下载数据后核对（见 clip_offset 参数）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COL_SUBJECT = "Subject Number"
COL_STROKE = "Annotation Level 1\n(Stroke Type)"
COL_SKILL = "Annotation Level 2\n(Skill Level)"
COL_START = "Annotation Start Time"
COL_STOP = "Annotation Stop Time"
COL_LAND_H = "Annotation Level 3\n(Landing Location - Horizontal)"
COL_LAND_V = "Annotation Level 3\n(Landing Location - Vertical)"
COL_HIT = "Annotation Level 4\n(Hitting Location, major voting)"
COL_SOUND = "Annotation Level 5\n(Hitting Sound, major voting)"


def load_annotations(xlsx_path: str | Path, stroke: str = "Forehand Clear") -> pd.DataFrame:
    df = pd.read_excel(xlsx_path)
    df = df[df[COL_STROKE] == stroke].copy()
    for c in (COL_LAND_H, COL_LAND_V, COL_HIT, COL_SOUND):
        if c in df:
            df = df[df[c] != "NoVid"]
    out = pd.DataFrame({
        "subject": df[COL_SUBJECT].astype(str),
        "start": df[COL_START],
        "stop": df[COL_STOP],
        "skill_level": df[COL_SKILL],
        "landing_h": df.get(COL_LAND_H),
        "landing_v": df.get(COL_LAND_V),
        "hitting_location": df.get(COL_HIT),
        "hitting_sound": df.get(COL_SOUND),
    })
    return out.reset_index(drop=True)


def evaluate_on_msb(annotations: pd.DataFrame, video_for_subject, model_path: str,
                    clip_offset: float = 0.0, limit: int | None = None) -> pd.DataFrame:
    """对每个片段：截取视频 → 提取关键点 → 评分。返回含系统总分与教练等级的表格。

    video_for_subject(subject) -> (视频路径, 视频起始时间)：由使用者根据下载后的目录结构提供。
    """
    import cv2

    from peskill.perception.pose_mediapipe import extract_pose
    from peskill.pipeline import analyze

    rows = []
    for k, r in annotations.iterrows():
        if limit is not None and k >= limit:
            break
        video, t0 = video_for_subject(r["subject"])
        start = float(r["start"]) - t0 + clip_offset
        stop = float(r["stop"]) - t0 + clip_offset
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        tmp = Path("data/msb_clips") / f"{r['subject']}_{k}.mp4"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        _cut(video, start, stop, tmp)
        try:
            seq = extract_pose(tmp, model_path, view="side")
            rep = analyze(seq).to_dict()
            rows.append({"subject": r["subject"], "clip": k, "skill_level": r["skill_level"],
                         "system_total": rep["total"], "coverage": rep["coverage"],
                         **{f"s_{i['id']}": i["score"] for i in rep["indicators"]}})
        except Exception as e:  # 单个片段失败不中断
            rows.append({"subject": r["subject"], "clip": k, "skill_level": r["skill_level"], "error": str(e)})
        _ = fps
    return pd.DataFrame(rows)


def _cut(video: str | Path, start: float, stop: float, out: Path) -> None:
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(start, 0):.3f}", "-to", f"{stop:.3f}",
                    "-i", str(video), "-c:v", "libx264", "-preset", "veryfast", str(out)], check=True)
