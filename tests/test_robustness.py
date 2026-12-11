"""真实视频鲁棒性：没有击球、多次击球、慢动作导出、持拍手选错、遮挡与低帧率。"""
import numpy as np
import pytest

from peskill.analysis.quality import check_footage
from peskill.analysis.segmentation import find_strokes
from peskill.core.pose import PoseSequence
from peskill.data.synthetic import SynthConfig, generate
from peskill.pipeline import NoStrokeError, analyze_clip


def standing(fps=240, n=480, seed=0):
    """站着不动：第一帧姿势加上关键点抖动。"""
    s, _ = generate(SynthConfig(fps=fps, seed=seed))
    rng = np.random.default_rng(seed)
    img = np.repeat(s.image[:1], n, axis=0).copy()
    img[..., :2] += rng.normal(0, 0.003, img[..., :2].shape)
    return PoseSequence(img, fps, s.width, s.height, "side", "right")


def multi(k=3, fps=240, flaws_each=(("elbow_low",),) * 3, pause=120):
    parts = []
    for i in range(k):
        s, _ = generate(SynthConfig(fps=fps, seed=20 + i, flaws=flaws_each[i % len(flaws_each)]))
        parts += [s.image, np.repeat(s.image[-1:], pause, axis=0)]
    return PoseSequence(np.concatenate(parts), fps, s.width, s.height, "side", "right")


def test_standing_is_not_a_stroke():
    det = find_strokes(standing(), "overhead")
    assert det.segments == [] and det.reason == "small_motion"
    with pytest.raises(NoStrokeError) as e:
        analyze_clip(standing(), "forehand_clear")
    assert e.value.code == "NO_STROKE" and "拍摄建议" in str(e.value)


def test_no_person():
    s = standing()
    s.image[:] = np.nan
    assert find_strokes(s, "overhead").reason == "no_person"


def test_wrong_stroke_type_rejected():
    s, _ = generate(SynthConfig(fps=240, seed=1))       # 高远球（头顶击球）
    with pytest.raises(NoStrokeError) as e:
        analyze_clip(s, "forehand_serve_high")          # 发高远球要求腰下击球
    assert "动作" in e.value.item.message


def test_multiple_strokes_split_and_consistency():
    seq = multi(3, flaws_each=(("elbow_low",), ("elbow_low", "bent_elbow"), ("elbow_low",)))
    clip = analyze_clip(seq, "forehand_clear")
    assert len(clip.strokes) == 3
    contacts = [s.contact for s in clip.segments]
    assert all(b - a > 240 for a, b in zip(contacts, contacts[1:]))
    rep = clip.report()
    assert len(rep["strokes"]) == 3 and sum(s["main"] for s in rep["strokes"]) == 1
    rec = {r["id"] for r in rep["consistency"]["recurring_issues"]}
    assert "elbow_height" in rec                         # 三次都有的问题
    # 报告帧号是原视频中的帧号
    main = clip.main_segment
    assert rep["contact_frame"] == main.contact
    assert all(main.start <= i["evidence_frame"] < main.end for i in rep["issues"] if i["evidence_frame"] is not None)
    assert any(q["code"] == "MULTI_STROKE" for q in rep["quality"]["items"])


def test_backswing_peak_not_counted_as_second_stroke():
    for seed in range(6):
        s, _ = generate(SynthConfig(fps=240, seed=seed))
        assert len(find_strokes(s, "overhead").segments) == 1


@pytest.mark.parametrize("true_fps", [120, 240])
def test_slowmo_export_detected(true_fps):
    s, _ = generate(SynthConfig(fps=true_fps, seed=4))
    s.fps = 30                                           # 慢动作按 30 帧/秒导出
    clip = analyze_clip(s, "forehand_clear")
    assert clip.fps_assumed and clip.fps == true_fps
    rep = clip.report()
    assert rep["quality"]["items"][0]["code"] == "SLOWMO_ASSUMED"
    acc = next(i for i in rep["indicators"] if i["id"] == "accel_duration")
    assert acc["confidence"] <= 0.5 and acc["low_confidence"]
    # 用户明确给出帧率时不再推测
    s2, _ = generate(SynthConfig(fps=true_fps, seed=4))
    s2.fps = 30
    assert not analyze_clip(s2, "forehand_clear", fps_given=True).fps_assumed


def test_normal_30fps_not_mistaken_for_slowmo():
    s, _ = generate(SynthConfig(fps=30, seed=4))
    clip = analyze_clip(s, "forehand_clear")
    assert not clip.fps_assumed
    rep = clip.report()
    codes = {q["code"] for q in rep["quality"]["items"]}
    assert "LOW_FPS" in codes
    timing = {i["id"]: i for i in rep["indicators"] if i["id"] in ("accel_duration", "kinetic_chain")}
    assert all(i["status"] == "不可测" for i in timing.values())


def test_wrong_hand_switched():
    s, _ = generate(SynthConfig(fps=240, seed=5, flaws=("elbow_low",)))
    wrong = PoseSequence(s.image, 240, s.width, s.height, "side", "left")
    clip = analyze_clip(wrong, "forehand_clear")
    assert clip.handedness == "right"
    rep = clip.report()
    assert rep["quality"]["items"][0]["code"] == "HAND_SWITCHED"
    assert "elbow_height" in {i["id"] for i in rep["issues"]}


def test_left_handed_player():
    s, _ = generate(SynthConfig(fps=240, seed=6, flaws=("elbow_low",)))
    lefty = s.mirrored()                                 # 左手持拍者
    clip = analyze_clip(lefty, "forehand_clear")
    assert clip.handedness == "left"
    assert not any(q.code == "HAND_SWITCHED" for q in clip.quality)
    assert "elbow_height" in {i["id"] for i in clip.report()["issues"]}


def test_occluded_arm_lowers_confidence():
    s, _ = generate(SynthConfig(fps=240, seed=7, flaws=("offhand_down",)))
    s.image[:, [13, 15], 2] = 0.35                       # 非持拍手臂几乎看不见
    clip = analyze_clip(s, "forehand_clear")
    rep = clip.report()
    off = next(i for i in rep["indicators"] if i["id"] == "offhand_raise")
    assert off["status"] == "不可测" and "遮挡" in off["note"]
    assert any(q["code"] == "OCCLUDED" for q in rep["quality"]["items"])
    s.image[:, [13, 15], 2] = 0.5                        # 部分遮挡：仍评分，但标注可信度较低
    off = next(i for i in analyze_clip(s, "forehand_clear").report()["indicators"] if i["id"] == "offhand_raise")
    assert off["status"] != "不可测" and off["low_confidence"]


def test_out_of_frame_and_small_person():
    s, _ = generate(SynthConfig(fps=240, seed=8))
    big = s.image.copy()
    big[..., 1] = (big[..., 1] - 0.5) * 1.6 + 0.6         # 放大并下移：脚出画
    items = {q.code for q in check_footage(PoseSequence(big, 240, s.width, s.height, "side", "right"))}
    assert "OUT_OF_FRAME" in items
    small = s.image.copy()
    small[..., :2] = (small[..., :2] - 0.5) * 0.3 + 0.5   # 人很小
    items = {q.code for q in check_footage(PoseSequence(small, 240, s.width, s.height, "side", "right"))}
    assert "SMALL_PERSON" in items


def test_left_right_swap_fixed():
    from peskill.analysis.preprocess import fix_lr_swaps
    s, _ = generate(SynthConfig(fps=240, seed=9, flaws=("elbow_low",)))
    bad = s.image.copy()
    arms = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]
    L, R = [a for a, _ in arms], [b for _, b in arms]
    frames = list(range(100, 106)) + list(range(240, 243))      # 引拍和击球附近各标反几帧
    for t in frames:
        bad[t, L + R] = bad[t, R + L]
    fixed, n = fix_lr_swaps(bad)
    assert n == len(frames)
    assert np.allclose(fixed, s.image)
    assert fix_lr_swaps(s.image)[1] == 0                         # 正常数据不应被改动
    clean_rep = analyze_clip(s, "forehand_clear").report()
    bad_rep = analyze_clip(PoseSequence(bad, 240, s.width, s.height, "side", "right"), "forehand_clear").report()
    assert bad_rep["total"] == clean_rep["total"]
