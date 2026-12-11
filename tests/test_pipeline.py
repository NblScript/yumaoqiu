import numpy as np
import pytest

from peskill.analysis.calibration import fit_weights, group_cv, icc
from peskill.analysis.metrics import Context
from peskill.analysis.scoring import interval_score
from peskill.data.synthetic import SynthConfig, generate
from peskill.feedback.ideal_self import make_ideal
from peskill.pipeline import analyze
from peskill.storage.db import Archive
from peskill.tracking.profile import student_profile
from peskill.tracking.skill_tracing import BKTParams, SkillTracker, fit_params, prediction_auc

FLAW_TO_CODE = {
    "no_turn": "E_TURN",
    "elbow_low": "E_ELBOW_LOW",
    "offhand_down": "E_OFFHAND",
    "contact_behind": "E_CONTACT_BEHIND",
    "bent_elbow": "E_ELBOW_BENT",
    "no_follow": "E_NO_FOLLOW",
    "no_shift": "E_NO_SHIFT",
    "chain_wrong": "E_CHAIN",
}


def run(flaws=(), fps=120, **kw):
    seq, depth = generate(SynthConfig(fps=fps, flaws=tuple(flaws), **kw))
    return analyze(seq, "forehand_clear", Context(landing_depth=depth))


def test_interval_score():
    assert interval_score(5, 0, 10, 1) == 1.0
    assert interval_score(11, 0, 10, 1) == pytest.approx(np.exp(-1))
    assert np.isnan(interval_score(float("nan"), 0, 1, 1))


def test_clean_swing_scores_high():
    rep = run().to_dict()
    assert rep["total"] >= 95
    ph = rep["phases"]
    assert ph["backswing"]["start_s"] < ph["acceleration"]["start_s"] < rep["contact_frame"] / rep["fps"]


@pytest.mark.parametrize("flaw,code", FLAW_TO_CODE.items())
def test_injected_flaw_is_detected(flaw, code):
    rep = run([flaw]).to_dict()
    codes = [i["code"] for i in rep["issues"]]
    assert code in codes, (flaw, codes)
    assert rep["total"] < run().to_dict()["total"]


def test_left_handed_matches_right_handed():
    seq, d = generate(SynthConfig(flaws=("elbow_low",)))
    r = analyze(seq, "forehand_clear", Context(landing_depth=d)).to_dict()
    l = analyze(seq.mirrored(), "forehand_clear", Context(landing_depth=d)).to_dict()
    assert r["total"] == pytest.approx(l["total"], abs=0.5)


def test_missing_racket_is_reported_not_scored():
    rep = run().to_dict()
    pron = next(i for i in rep["indicators"] if i["id"] == "forearm_pronation")
    assert pron["status"] == "不可测"
    assert rep["coverage"] < 1


def test_ideal_self_fixes_arm_issues():
    an = run(["elbow_low", "offhand_down", "bent_elbow"])
    ideal, cors = make_ideal(an)
    assert cors
    after = analyze(ideal, an.standard, Context(landing_depth=None), phases=an.phases)
    fixed = {r.id: r.score for r in after.card.indicators}
    for iid in ("elbow_height", "offhand_raise", "elbow_extension"):
        assert fixed[iid] > 0.9, iid
    # 骨长保持不变
    from peskill.core import pose as P
    a, b = an.seq.xy(), ideal.xy()
    la = np.linalg.norm(a[:, P.R_ELBOW] - a[:, P.R_WRIST], axis=-1)
    lb = np.linalg.norm(b[:, P.R_ELBOW] - b[:, P.R_WRIST], axis=-1)
    assert np.allclose(la, lb, atol=1e-6)


def test_calibration_and_icc():
    rng = np.random.default_rng(0)
    S = rng.uniform(0, 1, (40, 5))
    true_w = np.array([3, 1, 0, 0, 1.0])
    y = S @ true_w + rng.normal(0, 0.05, 40)
    cal = fit_weights(S, y, list("abcde"), np.ones(5), lam=0.01)
    assert cal.weights[0] > cal.weights[2]
    res = group_cv(S, y, np.arange(40) // 4, list("abcde"), np.ones(5), lam=0.01)
    assert res["pearson_r"] > 0.9
    ratings = y[:, None] + rng.normal(0, 0.05, (40, 3))
    assert icc(ratings)["icc_2_k"] > 0.9


def test_skill_tracing_learns_and_predicts():
    tr = SkillTracker(BKTParams())
    for day, s in enumerate([0.2, 0.3, 0.9, 1.0, 1.0, 1.0]):
        tr.observe(day * 7, {"elbow_height": s})
    assert tr.mastery()["elbow_height"] > 0.8
    seqs = [[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]] * 5
    prm = fit_params(seqs)
    assert prediction_auc(seqs, prm) > 0.6


def test_archive_and_profile(tmp_path):
    db = Archive(tmp_path / "t.db")
    db.upsert_student("S1", "测试", "1班")
    for d, fl in [("2026-09-01", ["elbow_low", "no_follow"]), ("2026-09-08", ["no_follow"]), ("2026-09-15", [])]:
        db.add_session("S1", run(fl).to_dict(), d)
    prof = student_profile(db, "S1")
    assert len(prof["growth"]) == 3
    assert prof["growth"][-1]["total"] > prof["growth"][0]["total"]
    assert prof["recommendations"]


def test_serve_standard_runs():
    seq, d = generate(SynthConfig())
    rep = analyze(seq, "forehand_serve_high", Context(landing_depth=d)).to_dict()
    assert rep["stroke"] == "forehand_serve_high"
    assert rep["total"] is not None
