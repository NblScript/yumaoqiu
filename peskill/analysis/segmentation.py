"""击球检测与多次击球切分。

一段视频里可能没有击球（站着不动、走动），也可能连续击球多次。
判断“是不是一次击球”主要看几何特征，而不是速度——速度依赖帧率，
低帧率或慢动作导出时会失真，而关键点抖动在高帧率下也能产生不小的“速度”：
- 挥拍幅度：手腕运动范围 ≥ 1.2 个躯干长（站立抖动约 0.2，一次高远球约 2~3）；
- 运动路程：引拍到随挥手腕走过的路程 ≥ 2 个躯干长；
- 击球位置：过头类动作（高远球）击球时手腕高于肩 0.2 个躯干长以上；
  下手类动作（发高远球）击球时手腕低于肩；
- 识别率：该段内识别到人的帧 ≥ 60%；
- 持拍手：持拍手腕的峰值速度不低于另一只手的 0.8 倍（否则多半是持拍手选错了，
  非持拍手上举、回收的动作也有不小的幅度）。

切分分两轮：第一轮在每个速度峰值附近试探，过滤掉不像击球的峰值，并合并同一次挥拍里的
多个峰值（引拍时的速度峰常被误当成另一次击球，保留峰值更高的那个）；第二轮按相邻击球
的中点重新切分，再对每段做分期。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from peskill.analysis.kinematics import Kinematics
from peskill.analysis.phases import Phases, detect_phases
from peskill.analysis.preprocess import clean
from peskill.core import pose as P
from peskill.core.pose import PoseSequence

MIN_AMPLITUDE = 1.2      # 躯干长
MIN_PATH = 2.0           # 躯干长
OVERHEAD_MIN = 0.2       # 击球时手腕高出肩部（躯干长）
MIN_DETECTED = 0.6       # 段内识别到人的帧占比


@dataclass
class StrokeSegment:
    start: int                 # 在原视频中的起止帧（左闭右开）
    end: int
    phases: Phases             # 相对 start 的分期
    peak_speed: float          # 手腕峰值速度（躯干长/秒，按当前帧率计算）
    amplitude: float           # 挥拍幅度（躯干长）
    path: float                # 手腕路程（躯干长）
    contact_height: float      # 击球时手腕相对肩部高度（躯干长，向上为正）
    detected: float            # 段内识别到人的帧占比

    @property
    def contact(self) -> int:
        return self.start + self.phases.contact

    @property
    def swing(self) -> tuple[int, int]:
        """挥拍主体（引拍起点到随挥结束）在原视频中的帧区间。"""
        return self.start + self.phases.backswing_start, self.start + self.phases.follow_end

    def accel_seconds(self, fps: float) -> float:
        return (self.phases.contact - self.phases.accel_start) / fps


@dataclass
class Detection:
    segments: list[StrokeSegment] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)   # 被过滤的候选及原因
    detected_ratio: float = 0.0                           # 全片识别到人的帧占比

    @property
    def reason(self) -> str | None:
        """没有找到击球时，最主要的原因。"""
        if self.segments:
            return None
        if self.detected_ratio < 0.3:
            return "no_person"
        if not self.rejected:
            return "no_motion"
        order = ["other_hand", "low_detection", "not_in_zone", "small_motion"]
        found = {r["reason"] for r in self.rejected}
        return next((r for r in order if r in found), "small_motion")


def _measure(raw: PoseSequence, a: int, b: int, contact_zone: str) -> tuple[StrokeSegment, str | None]:
    sub_raw = raw.slice(a, b)
    detected = float(np.mean(~np.isnan(sub_raw.image[:, 0, 0]))) if b > a else 0.0
    k = Kinematics(clean(sub_raw))
    ph = detect_phases(k)
    w = k.p(P.R_WRIST)
    lo, hi = ph.backswing_start, ph.follow_end + 1
    seg_w = w[lo:hi]
    ext = np.nanmax(seg_w, axis=0) - np.nanmin(seg_w, axis=0)
    amplitude = float(np.hypot(*ext) / k.torso)
    path = float(np.nansum(np.linalg.norm(np.diff(seg_w, axis=0), axis=1)) / k.torso)
    contact_h = float((w[ph.contact, 1] - k.mid_shoulder[ph.contact, 1]) / k.torso)
    peak = float(np.nanmax(k.wrist_speed[lo:hi])) if hi > lo else 0.0
    off_peak = float(np.nanmax(k.speed(P.L_WRIST)[lo:hi])) if hi > lo else 0.0
    seg = StrokeSegment(a, b, ph, peak, amplitude, path, contact_h, detected)

    reason = None
    if detected < MIN_DETECTED:
        reason = "low_detection"
    elif amplitude < MIN_AMPLITUDE or path < MIN_PATH:
        reason = "small_motion"
    elif peak < 0.8 * off_peak:
        reason = "other_hand"
    elif contact_zone == "overhead" and contact_h < OVERHEAD_MIN:
        reason = "not_in_zone"
    elif contact_zone == "underhand" and contact_h > 0:
        reason = "not_in_zone"
    return seg, reason


def find_strokes(raw: PoseSequence, contact_zone: str = "any", max_strokes: int = 12) -> Detection:
    """raw：未预处理的关键点序列（右手或左手均可，内部会统一为右手）。"""
    raw = raw.as_right_handed()
    n = raw.n_frames
    det = Detection(detected_ratio=float(np.mean(~np.isnan(raw.image[:, 0, 0]))) if n else 0.0)
    if n < 8 or det.detected_ratio < 0.3:
        return det

    kin = Kinematics(clean(raw))
    v = np.nan_to_num(kin.wrist_speed)
    if v.max() <= 0:
        return det
    peaks, _ = find_peaks(v, distance=max(3, int(round(0.4 * raw.fps))), prominence=0.25 * v.max())
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(v))])
    peaks = np.sort(peaks[np.argsort(v[peaks])[::-1][: max_strokes * 3]])

    # 第一轮：逐个峰值试探
    accepted: list[StrokeSegment] = []
    for i, pk in enumerate(peaks):
        a = 0 if i == 0 else (peaks[i - 1] + pk) // 2
        b = n if i == len(peaks) - 1 else (pk + peaks[i + 1]) // 2
        seg, reason = _measure(raw, int(a), int(b), contact_zone)
        if reason:
            det.rejected.append({"frame": int(pk), "reason": reason, "amplitude": round(seg.amplitude, 2),
                                 "contact_height": round(seg.contact_height, 2)})
            continue
        # 合并同一次挥拍中的多个峰（窗口重叠时保留峰值更高者）
        if accepted:
            pa, pb = accepted[-1].swing
            ca, cb = seg.swing
            if ca <= pb and pa <= cb:
                if seg.peak_speed > accepted[-1].peak_speed:
                    accepted[-1] = seg
                continue
        accepted.append(seg)

    # 第二轮：按相邻击球的中点重新切分
    contacts = [s.contact for s in accepted][:max_strokes]
    for i, c in enumerate(contacts):
        a = 0 if i == 0 else (contacts[i - 1] + c) // 2
        b = n if i == len(contacts) - 1 else (c + contacts[i + 1]) // 2
        seg, reason = _measure(raw, int(a), int(b), contact_zone)
        if reason is None:
            det.segments.append(seg)
        else:
            det.rejected.append({"frame": int(c), "reason": reason, "amplitude": round(seg.amplitude, 2),
                                 "contact_height": round(seg.contact_height, 2)})
    return det
