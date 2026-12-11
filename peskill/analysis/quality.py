"""拍摄质量检查：帧率、识别率、出画、遮挡、人物大小、机位。

每一项给出等级（error 无法分析 / warn 影响结果 / info 提示）、说明和改进建议，
供前端显示在报告最上方，也用于判断哪些指标的可信度要打折扣。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from peskill.core import pose as P
from peskill.core.pose import PoseSequence


@dataclass
class QualityItem:
    code: str
    level: str          # error / warn / info
    message: str
    hint: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


SHOOTING_HINT = "拍摄建议：手机横放在三脚架上，位于持拍手一侧的正侧面，距离 4~6 米，全身和球拍完整入画，用 120 或 240 帧/秒慢动作拍摄。"

NO_STROKE_MESSAGES = {
    "no_person": ("画面中几乎没有识别到人。", "请确认人物完整入画、光线充足，不要逆光拍摄。"),
    "no_motion": ("没有检测到挥拍动作。", "请确认视频里包含一次完整的击球动作。"),
    "small_motion": ("没有检测到完整的击球动作：手臂的运动幅度太小。",
                     "请确认视频里包含一次完整的击球（从引拍到随挥结束），而不只是站立或走动。"),
    "not_in_zone": ("检测到挥拍，但击球位置和所选动作不符。",
                    "例如高远球应在头顶上方击球，发高远球应在腰部以下击球。请检查选择的动作类型是否正确。"),
    "low_detection": ("挥拍过程中很多帧没有识别到人，无法分析。",
                      "请确认挥拍时人物完整入画，没有被遮挡，画面不要太暗或太模糊。"),
    "other_hand": ("检测到的挥拍手与所选持拍手不一致。", "请检查持拍手是否选对。"),
}

# 主要检查的身体部位（右手化之后：持拍侧为右）
BODY_PARTS = {
    "持拍手臂": [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST],
    "非持拍手臂": [P.L_ELBOW, P.L_WRIST],
    "髋部": [P.L_HIP, P.R_HIP],
    "腿部": [P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE],
}


def check_footage(raw: PoseSequence, window: tuple[int, int] | None = None) -> list[QualityItem]:
    """raw：未预处理的序列；window：挥拍主体所在帧区间（左闭右开），默认整段。"""
    seq = raw.as_right_handed()
    a, b = window or (0, seq.n_frames)
    a, b = max(0, a), min(seq.n_frames, max(b, a + 1))
    img = seq.image[a:b]
    items: list[QualityItem] = []

    fps = seq.fps
    if fps < 60:
        items.append(QualityItem("LOW_FPS", "warn", f"视频帧率只有 {fps:.0f} 帧/秒，击球瞬间前后的动作细节会丢失，"
                                 "发力顺序、加速时长等时间类指标误差较大。", "建议用 120 或 240 帧/秒慢动作拍摄。"))
    elif fps < 100:
        items.append(QualityItem("FPS_FAIR", "info", f"视频帧率 {fps:.0f} 帧/秒，可以分析；"
                                 "用 120 帧/秒以上拍摄能更准确地捕捉击球瞬间。"))

    found = ~np.isnan(img[:, 0, 0])
    if found.mean() < 0.9:
        items.append(QualityItem("LOW_DETECTION", "warn", f"挥拍过程中有 {100 * (1 - found.mean()):.0f}% 的帧没有识别到人，"
                                 "这些帧用前后帧插值补齐。", "动作过快导致模糊时，可以提高快门速度或增加光线。"))
    img = img[found]
    if len(img) == 0:
        return items

    # 出画：坐标超出画面（MediaPipe 会推测画面外的关键点位置）
    def out_ratio(joints, axis_checks):
        bad = np.zeros(len(img), bool)
        for j in joints:
            x, y = img[:, j, 0], img[:, j, 1]
            for check in axis_checks:
                bad |= check(x, y)
        return float(bad.mean())

    edges = [lambda x, y: x < 0, lambda x, y: x > 1, lambda x, y: y < 0, lambda x, y: y > 1]
    parts_out = []
    if out_ratio([P.NOSE], edges) > 0.1:
        parts_out.append("头部")
    if out_ratio([P.L_ANKLE, P.R_ANKLE, P.L_HEEL, P.R_HEEL], edges) > 0.1:
        parts_out.append("脚部")
    if out_ratio([P.R_WRIST, P.R_ELBOW], edges) > 0.1:
        parts_out.append("持拍手臂")
    if parts_out:
        items.append(QualityItem("OUT_OF_FRAME", "warn", f"挥拍过程中{ '、'.join(parts_out)}多次超出画面，"
                                 "相关指标是根据推测的位置计算的。", "请把手机放远一些或调整角度，让举拍时的手臂和双脚都在画面内。"))

    # 遮挡：关键点可见度
    vis = img[..., 2]
    occluded = [name for name, js in BODY_PARTS.items() if float(np.mean(vis[:, js])) < 0.5]
    if occluded:
        items.append(QualityItem("OCCLUDED", "warn", f"{'、'.join(occluded)}的关键点可见度较低（被身体或物体遮挡），"
                                 "涉及这些部位的指标可信度会降低。",
                                 "侧面机位应放在持拍手一侧；非持拍手臂可以用身后机位补充。"))

    # 人物大小：头顶到脚踝占画面高度的比例
    top = img[:, P.NOSE, 1]
    bottom = np.nanmax(img[:, [P.L_ANKLE, P.R_ANKLE], 1], axis=1)
    height = float(np.nanmedian(bottom - top))
    if height < 0.3:
        items.append(QualityItem("SMALL_PERSON", "warn", f"人物只占画面高度的 {100 * height:.0f}% 左右，关键点定位误差较大。",
                                 "请靠近一些拍摄，让人物占画面高度的一半以上（举拍时仍要完整入画）。"))

    # 机位：侧面拍摄时脚掌在画面中应有明显长度（身后拍摄时脚掌被透视压缩）
    if seq.view == "side":
        xy = seq.slice(a, b).xy()[found]
        foot = np.linalg.norm(xy[:, P.L_FOOT] - xy[:, P.L_HEEL], axis=-1)
        shank = np.linalg.norm(xy[:, P.L_KNEE] - xy[:, P.L_ANKLE], axis=-1)
        ok = shank > 1e-6
        if ok.sum() > 5 and float(np.nanmedian(foot[ok] / shank[ok])) < 0.18:
            items.append(QualityItem("VIEW", "info", "从脚的朝向看，这段视频可能不是从正侧面拍摄的，"
                                     "部分角度类指标会有偏差。", "侧面机位应与球网平行、正对持拍手一侧。"))
    return items


def no_stroke_item(reason: str | None) -> QualityItem:
    msg, hint = NO_STROKE_MESSAGES.get(reason or "no_motion", NO_STROKE_MESSAGES["no_motion"])
    return QualityItem("NO_STROKE", "error", msg, f"{hint}{SHOOTING_HINT}")
