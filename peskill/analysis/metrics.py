"""技术指标计算。

每个指标函数接收运动学对象、分期结果和上下文，返回 Measurement。
指标与标准区间、权重、错误类型的对应关系写在 standards/*.yaml 里，
新增运动项目时，主要工作是写新的 YAML 并按需补充指标函数。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from peskill.analysis.kinematics import Kinematics, angle_at, segment_angle
from peskill.analysis.phases import Phases
from peskill.core import pose as P


@dataclass
class Measurement:
    value: float = float("nan")
    frame: int | None = None          # 证据帧
    available: bool = True
    note: str = ""
    confidence: float = 1.0           # 0~1：关键点可见度、帧率等因素综合后的可信度


# 每个指标依赖的关键点（右手坐标），用于计算可信度和在画面上高亮
METRIC_JOINTS = {
    "trunk_turn": {11, 12, 23, 24}, "elbow_height": {12, 14}, "offhand_raise": {11, 13, 15},
    "weight_back": {23, 24, 27, 28}, "kinetic_chain": {12, 14, 16, 23, 24}, "forearm_pronation": {14, 16},
    "accel_duration": {14, 16}, "contact_arm_angle": {12, 14, 16}, "contact_front": {12, 16},
    "elbow_extension": {12, 14, 16}, "contact_below_waist": {16, 23, 24}, "follow_drop": {14, 16},
    "follow_up": {14, 16}, "weight_shift": {23, 24, 27, 28},
}
# 依赖准确时间（帧率）的指标
TIME_BASED = {"accel_duration", "kinetic_chain"}
# 指标取值的物理范围（从数据学习区间时不越界）
METRIC_BOUNDS = {
    "trunk_turn": (0, 90), "contact_arm_angle": (0, 180), "elbow_extension": (0, 180),
    "kinetic_chain": (0, 1), "template_dtw": (0, None), "landing_depth": (0, None),
    "accel_duration": (0, None), "forearm_pronation": (0, None),
}
# 区间是定义而不是统计量的指标（例如“发力顺序是否正确”），不从数据学习
NOT_LEARNED = {"kinetic_chain"}
# 取击球瞬间那一帧的指标：低帧率下击球帧可能差一帧，手腕位置变化大
CONTACT_INSTANT = {"contact_front", "contact_arm_angle", "elbow_extension", "contact_below_waist"}


@dataclass
class Context:
    landing_depth: float | None = None   # 落点深度（离网距离/半场长），来自羽毛球追踪或人工测量
    template: np.ndarray | None = None   # 标准动作模板特征（DTW 用）
    extra: dict = field(default_factory=dict)


MetricFn = Callable[[Kinematics, Phases, Context], Measurement]
REGISTRY: dict[str, MetricFn] = {}


def metric(name: str):
    def deco(fn: MetricFn) -> MetricFn:
        REGISTRY[name] = fn
        return fn
    return deco


def _unavailable(note: str) -> Measurement:
    return Measurement(available=False, note=note)


def _argmax_in(arr: np.ndarray, a: int, b: int) -> int:
    b = max(b, a + 1)
    return a + int(np.nanargmax(arr[a:b]))


# ---------------- 引拍阶段 ----------------
@metric("trunk_turn")
def trunk_turn(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """侧身程度（度）：肩连线相对"正对球网"的转动角，0 为正对，90 为完全侧身。

    有世界坐标时用三维肩连线计算；只有二维时用肩宽投影比例近似（精度较低）。
    """
    a, b = ph.backswing_start, max(ph.accel_start, ph.backswing_start + 1)
    w = k.seq.world
    if w is not None and not np.isnan(w[a:b, [P.L_SHOULDER, P.R_SHOULDER]]).all():
        d = w[:, P.L_SHOULDER] - w[:, P.R_SHOULDER]
        if k.seq.view == "back":
            ang = np.degrees(np.arctan2(np.abs(d[:, 2]), np.abs(d[:, 0]) + 1e-9))
        else:  # 侧面机位：正对球网时肩线沿镜头纵深方向
            ang = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 2]) + 1e-9))
        f = _argmax_in(ang, a, b)
        return Measurement(float(ang[f]), f)
    width = np.linalg.norm(k.p(P.L_SHOULDER) - k.p(P.R_SHOULDER), axis=-1) / k.torso
    ratio = np.clip(width / 0.75, 0, 1)  # 0.75：肩宽与躯干长的经验比例
    ang = np.degrees(np.arcsin(ratio)) if k.seq.view == "side" else np.degrees(np.arccos(ratio))
    f = _argmax_in(ang, a, b)
    return Measurement(float(ang[f]), f, note="二维近似")


@metric("elbow_height")
def elbow_height(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """引拍时持拍肘最高点相对肩的高度（躯干长度为单位，正值表示高于肩）。"""
    rel = (k.p(P.R_ELBOW)[:, 1] - k.p(P.R_SHOULDER)[:, 1]) / k.torso
    f = _argmax_in(rel, ph.backswing_start, ph.accel_start + 1)
    return Measurement(float(rel[f]), f)


@metric("offhand_raise")
def offhand_raise(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """引拍时非持拍手上举高度（手腕相对左肩，躯干长度为单位）。"""
    rel = (k.p(P.L_WRIST)[:, 1] - k.p(P.L_SHOULDER)[:, 1]) / k.torso
    f = _argmax_in(rel, ph.backswing_start, ph.accel_start + 1)
    return Measurement(float(rel[f]), f)


@metric("weight_back")
def weight_back(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """引拍末重心位置：髋中点在前脚(0)到后脚(1)之间的位置。仅侧面机位可测。"""
    if k.seq.view != "side":
        return _unavailable("需要侧面机位")
    f = ph.accel_start
    front, back = k.p(P.L_ANKLE)[f, 0], k.p(P.R_ANKLE)[f, 0]
    if abs(back - front) < 0.2 * k.torso:
        return Measurement(0.5, f, note="两脚前后距离过小")
    return Measurement(float((k.mid_hip[f, 0] - front) / (back - front)), f)


# ---------------- 挥拍加速阶段 ----------------
@metric("kinetic_chain")
def kinetic_chain(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """动力链顺序：躯干、上臂、前臂角速度峰值是否由近及远依次出现（0~1，1 为完全正确）。"""
    a = max(0, ph.accel_start - int(0.2 * k.fps))
    b = min(k.seq.n_frames, ph.contact + 2)
    if b - a < 4:
        return _unavailable("加速阶段帧数过少，需提高帧率")
    trunk = np.abs(k.angular_velocity(segment_angle(k.mid_hip, k.mid_shoulder)))
    upper = np.abs(k.angular_velocity(segment_angle(k.p(P.R_SHOULDER), k.p(P.R_ELBOW))))
    fore = np.abs(k.angular_velocity(segment_angle(k.p(P.R_ELBOW), k.p(P.R_WRIST))))
    peaks = [a + int(np.argmax(x[a:b])) for x in (trunk, upper, fore)]
    pairs = [(0, 1), (1, 2), (0, 2)]
    tol = max(1, int(round(0.008 * k.fps)))  # 允许约 8 毫秒的测量误差
    correct = sum(peaks[i] <= peaks[j] + tol for i, j in pairs)
    return Measurement(correct / len(pairs), peaks[-1], note=f"峰值帧 躯干{peaks[0]} 上臂{peaks[1]} 前臂{peaks[2]}")


@metric("forearm_pronation")
def forearm_pronation(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """前臂旋内（代理量，度）：加速阶段球拍轴相对前臂的转动幅度。需要球拍关键点。"""
    r = k.seq.racket
    if r is None or np.nanmean(r[ph.accel_start:ph.contact + 1, :, 2]) < 0.3:
        return _unavailable("需要球拍关键点模型")
    handle = np.stack([r[:, 0, 0] * k.seq.width, -r[:, 0, 1] * k.seq.height], -1)
    head = np.stack([r[:, 1, 0] * k.seq.width, -r[:, 1, 1] * k.seq.height], -1)
    rel = segment_angle(handle, head) - segment_angle(k.p(P.R_ELBOW), k.p(P.R_WRIST))
    seg = rel[ph.accel_start:ph.contact + 1]
    return Measurement(float(np.nanmax(seg) - np.nanmin(seg)), ph.contact)


@metric("accel_duration")
def accel_duration(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """挥拍加速时长（秒）：从引拍结束到击球。"""
    return Measurement((ph.contact - ph.accel_start) / k.fps, ph.accel_start)


# ---------------- 击球阶段 ----------------
@metric("contact_arm_angle")
def contact_arm_angle(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """击球时持拍臂（肩→腕）与竖直向上方向的夹角（度），越小击球点越高。"""
    f = ph.contact
    v = k.p(P.R_WRIST)[f] - k.p(P.R_SHOULDER)[f]
    ang = np.degrees(np.arctan2(abs(v[0]), v[1]))
    return Measurement(float(ang), f)


@metric("contact_front")
def contact_front(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """击球点前后：手腕相对持拍肩在朝网方向上的距离（躯干长度为单位，正值在前）。"""
    if k.seq.view != "side":
        return _unavailable("需要侧面机位")
    f = ph.contact
    d = (k.p(P.R_WRIST)[f, 0] - k.p(P.R_SHOULDER)[f, 0]) * k.net_direction / k.torso
    return Measurement(float(d), f)


@metric("elbow_extension")
def elbow_extension(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """击球时持拍肘关节角（度），180 为完全伸直。"""
    f = ph.contact
    ang = angle_at(k.p(P.R_SHOULDER)[f], k.p(P.R_ELBOW)[f], k.p(P.R_WRIST)[f])
    return Measurement(float(ang), f)


@metric("contact_below_waist")
def contact_below_waist(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """发球击球点高度：手腕相对髋部的高度（躯干长度为单位），用于提示发球违例风险。"""
    f = ph.contact
    return Measurement(float((k.p(P.R_WRIST)[f, 1] - k.mid_hip[f, 1]) / k.torso), f)


# ---------------- 随挥阶段 ----------------
@metric("follow_drop")
def follow_drop(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """随挥幅度：击球后手腕下落的距离（臂长为单位）。"""
    a, b = ph.contact, max(ph.follow_end + 1, ph.contact + 2)
    y = k.p(P.R_WRIST)[:, 1]
    f = a + int(np.argmin(y[a:b]))
    return Measurement(float((y[a] - y[f]) / k.arm_length), f)


@metric("follow_up")
def follow_up(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """发球随挥：击球后手腕上扬的最高点相对肩（躯干长度为单位）。"""
    a, b = ph.contact, max(ph.follow_end + 1, ph.contact + 2)
    rel = (k.p(P.R_WRIST)[:, 1] - k.p(P.R_SHOULDER)[:, 1]) / k.torso
    f = _argmax_in(rel, a, b)
    return Measurement(float(rel[f]), f)


@metric("weight_shift")
def weight_shift(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """重心前移：从引拍结束到随挥结束，髋中点向球网方向移动的距离（躯干长度为单位）。"""
    if k.seq.view != "side":
        return _unavailable("需要侧面机位")
    d = (k.mid_hip[ph.follow_end, 0] - k.mid_hip[ph.accel_start, 0]) * k.net_direction / k.torso
    return Measurement(float(d), ph.follow_end)


# ---------------- 击球效果 ----------------
@metric("landing_depth")
def landing_depth(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """落点深度：离网距离 / 半场长度（1.0 为底线）。需要羽毛球轨迹或人工测量的落点。"""
    if ctx.landing_depth is None or np.isnan(ctx.landing_depth):
        return _unavailable("需要羽毛球落点数据")
    return Measurement(float(ctx.landing_depth), None)


@metric("template_dtw")
def template_dtw(k: Kinematics, ph: Phases, ctx: Context) -> Measurement:
    """与标准动作模板的轨迹差异（DTW 平均距离，越小越接近）。需要标准动作模板。"""
    if ctx.template is None:
        return _unavailable("需要标准动作模板")
    from peskill.analysis.dtw import arm_features, dtw_distance
    from peskill.analysis.standard_builder import resample
    a = max(0, ph.backswing_start)
    b = min(k.seq.n_frames, ph.follow_end + 1)
    if b - a < 4:
        return _unavailable("挥拍帧数过少")
    feats = resample(np.nan_to_num(arm_features(k)[a:b]), len(ctx.template))
    dist, _ = dtw_distance(feats, ctx.template)
    return Measurement(float(dist), ph.contact)


def measure_all(kin: Kinematics, phases: Phases, ctx: Context, metric_names: list[str]) -> dict[str, Measurement]:
    out = {}
    for name in metric_names:
        fn = REGISTRY.get(name)
        if fn is None:
            out[name] = _unavailable(f"未实现的指标：{name}")
            continue
        try:
            out[name] = fn(kin, phases, ctx)
        except Exception as e:  # 单个指标失败不影响整体
            out[name] = _unavailable(f"计算失败：{e}")
    return out
