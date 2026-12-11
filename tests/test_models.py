"""模型能力：从标准动作数据学习区间、DTW 标准动作模板、羽毛球轨迹自动算落点。"""
import numpy as np
import pandas as pd
import pytest

from peskill.analysis.metrics import Context
from peskill.analysis.standard_builder import build_ranges, dba, run_build, swing_features
from peskill.analysis.standards import load_standard
from peskill.data.synthetic import FLAWS, SynthConfig, generate
from peskill.perception.court import HALF_COURT_LENGTH, CourtCalibration, landing_depth_ratio, landing_from_track
from peskill.pipeline import analyze, analyze_clip


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("bs")
    (d / "expert").mkdir()
    (d / "novice").mkdir()
    fl = list(FLAWS)
    for i in range(10):
        generate(SynthConfig(fps=240, seed=300 + i, skill=0.9))[0].save(d / "expert" / f"e{i}.npz")
    for i in range(6):
        generate(SynthConfig(fps=240, seed=400 + i, skill=0.3, flaws=(fl[i % 7], fl[(i + 3) % 7])))[0] \
            .save(d / "novice" / f"n{i}.npz")
    return d


def test_build_standard_end_to_end(dataset):
    out = dataset / "out"
    res = run_build([str(dataset / "expert")], "forehand_clear", out, [str(dataset / "novice")], min_n=8,
                    log=lambda *a: None)
    assert res["n_expert_swings"] == 10 and res["n_novice_swings"] == 6
    new = load_standard(out / "forehand_clear.yaml")
    assert "待指导教师审定" in new.status and "+data-" in new.version
    old = load_standard("forehand_clear")
    # 动作定义类指标不学习；有物理范围的指标不越界
    assert new.indicator("kinetic_chain").range == old.indicator("kinetic_chain").range
    assert new.indicator("elbow_extension").range[1] <= 180
    assert new.indicator("template_dtw").range[0] >= 0
    # 标准动作在新标准下仍是高分，初学者与标准动作的差距拉大
    c = res["check"]
    assert c["expert_new"] >= 95
    assert c["expert_new"] - c["novice_new"] > c["expert_old"] - c["novice_old"]
    # 区分度和原始数据都保存下来，供教师审定
    r = res["ranges"].set_index("id")
    assert r.loc["template_dtw", "auc"] > 0.65          # 明显高于随机（0.5）；下肢类问题不改变手臂轨迹
    assert (out / "forehand_clear_expert_values.csv").exists()
    assert (out / "forehand_clear_template.npz").exists()


def test_ranges_respect_min_width_and_bounds():
    std = load_standard("forehand_clear")
    df = pd.DataFrame({"elbow_extension": [179.0] * 10, "trunk_turn": np.linspace(60, 80, 10)})
    r = build_ranges(df, std, min_n=8).set_index("id")
    lo, hi = r.loc["elbow_extension", "range"]
    assert hi == 180 and hi - lo >= std.indicator("elbow_extension").tolerance - 1e-9
    assert r.loc["landing_depth", "updated"] == False  # noqa: E712  没有数据的不更新


def test_template_separates_good_and_flawed_swings():
    good = [analyze(generate(SynthConfig(fps=240, seed=500 + i, skill=0.9))[0]) for i in range(6)]
    tpl = dba([swing_features(a) for a in good])
    ctx = Context(template=tpl)
    d_good = analyze(generate(SynthConfig(fps=240, seed=600, skill=0.9))[0], ctx=ctx).measurements["template_dtw"]
    d_bad = analyze(generate(SynthConfig(fps=240, seed=601, flaws=("elbow_low", "no_follow")))[0],
                    ctx=ctx).measurements["template_dtw"]
    assert d_good.available and d_bad.value > 2 * d_good.value
    # 没有模板时该指标不可测，不影响总分
    m = analyze(generate(SynthConfig(fps=240, seed=602))[0]).measurements["template_dtw"]
    assert not m.available


def _court_and_track(tmp_path, depth_m=6.2, still_frames=5, header=("Frame", "Visibility", "X", "Y")):
    corners = np.array([[200, 300], [1080, 300], [1240, 700], [40, 700]], float)   # 网左、网右、底线右、底线左
    cal = CourtCalibration(corners)
    Hinv = np.linalg.inv(cal.H)
    import cv2
    court_pts = np.column_stack([np.linspace(1.0, 3.5, 30), np.linspace(-0.5, depth_m, 30)])
    court_pts = np.vstack([court_pts, np.repeat(court_pts[-1:], still_frames, axis=0)])
    px = cv2.perspectiveTransform(court_pts.reshape(-1, 1, 2).astype(np.float32), Hinv).reshape(-1, 2)
    rows = [(i, 1, x, y) for i, (x, y) in enumerate(px)] + [(len(px) + k, 0, 0, 0) for k in range(5)]
    p = tmp_path / "track.csv"
    pd.DataFrame(rows, columns=list(header)).to_csv(p, index=False)
    return p, corners


def test_landing_from_tracknet_csv(tmp_path):
    p, corners = _court_and_track(tmp_path)
    xy = landing_from_track(p, CourtCalibration(corners))
    assert abs(xy[1] - 6.2) < 0.05 and abs(landing_depth_ratio(xy) - 6.2 / HALF_COURT_LENGTH) < 0.01
    # 小写列名、落地后立即消失（没有静止帧）也能处理
    p2, _ = _court_and_track(tmp_path, depth_m=5.0, still_frames=0, header=("frame", "visible", "x", "y"))
    assert abs(landing_from_track(p2, CourtCalibration(corners))[1] - 5.0) < 0.05


def test_multi_stroke_skips_landing():
    parts = []
    for i in range(2):
        s, _ = generate(SynthConfig(fps=240, seed=700 + i))
        parts += [s.image, np.repeat(s.image[-1:], 120, axis=0)]
    from peskill.core.pose import PoseSequence
    seq = PoseSequence(np.concatenate(parts), 240, s.width, s.height, "side", "right")
    clip = analyze_clip(seq, "forehand_clear", Context(landing_depth=0.9))
    assert any(q.code == "LANDING_SKIPPED" for q in clip.quality)
    assert not clip.strokes[0].measurements["landing_depth"].available


def test_api_landing_from_track(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    import json
    from fastapi.testclient import TestClient
    from peskill.api.app import create_app
    from peskill.api.config import Settings
    from tests.test_api import npz_bytes, wait
    track, corners = _court_and_track(tmp_path, depth_m=6.5)
    with TestClient(create_app(Settings(data_dir=tmp_path / "srv", api_token=None))) as c:
        r = c.post("/api/analyses", files={"side": ("s.npz", npz_bytes(), "application/octet-stream"),
                                           "shuttle_track": ("t.csv", track.read_bytes(), "text/csv")},
                   data={"court_corners": json.dumps(corners.tolist())})
        job = wait(c, r.json()["job_id"])
        rep = c.get(job["result_url"]).json()["report"]
        assert rep["input"]["landing_source"] == "track"
        assert abs(rep["input"]["landing_depth"] - 6.5 / HALF_COURT_LENGTH) < 0.02
        ld = next(i for i in rep["indicators"] if i["id"] == "landing_depth")
        assert ld["status"] != "不可测"
        bad = c.post("/api/analyses", files={"side": ("s.npz", npz_bytes(), "application/octet-stream")},
                     data={"court_corners": "[[1,2]]"})
        assert bad.status_code == 422
