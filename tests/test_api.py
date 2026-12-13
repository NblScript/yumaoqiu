import io
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from peskill.api.app import create_app  # noqa: E402
from peskill.api.config import Settings  # noqa: E402
from peskill.data.synthetic import SynthConfig, generate  # noqa: E402


def npz_bytes(flaws=(), seed=0) -> bytes:
    seq, _ = generate(SynthConfig(flaws=tuple(flaws), seed=seed))
    buf = io.BytesIO()
    import numpy as np
    np.savez_compressed(buf, image=seq.image, fps=seq.fps, width=seq.width, height=seq.height,
                        view=seq.view, handedness=seq.handedness)
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, api_token=None))
    with TestClient(app) as c:
        yield c


def wait(c, job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.1)
    raise TimeoutError


def submit(c, flaws=(), **form):
    files = {"side": ("swing.npz", npz_bytes(flaws), "application/octet-stream")}
    r = c.post("/api/analyses", files=files, data=form)
    assert r.status_code == 202, r.text
    return wait(c, r.json()["job_id"])


def test_health_and_standards(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    strokes = {x["stroke"] for x in client.get("/api/standards").json()}
    assert {"forehand_clear", "forehand_serve_high"} <= strokes
    std = client.get("/api/standards/forehand_clear").json()
    assert std["indicators"] and std["calibrated_weights"] is None
    assert client.get("/api/standards/nope").status_code == 404


def test_analysis_job_end_to_end(client):
    job = submit(client, ["elbow_low", "bent_elbow"], student_id="S1", student_name="张三", class_name="1班",
                 landing_depth="0.8")
    assert job["status"] == "done", job
    res = client.get(job["result_url"]).json()
    rep = res["report"]
    codes = {i["code"] for i in rep["issues"]}
    assert {"E_ELBOW_LOW", "E_ELBOW_BENT"} <= codes
    assert rep["ideal_self"]["total_after"] > rep["total"]
    assert "ideal_self" in res["media_urls"] and "keyframe_1" in res["media_urls"]
    v = client.get(res["media_urls"]["ideal_self"])
    assert v.status_code == 200 and v.headers["content-type"] == "video/mp4" and len(v.content) > 1000
    img = client.get(res["media_urls"]["keyframe_1"])
    assert img.headers["content-type"] == "image/jpeg"
    assert "技术诊断报告" in client.get(f"/api/analyses/{res['session_id']}/text").text
    # 档案
    st = client.get("/api/students/S1").json()
    assert st["name"] == "张三" and st["class_name"] == "1班"
    assert len(client.get("/api/students/S1/sessions").json()) == 1
    prof = client.get("/api/students/S1/profile").json()
    assert prof["growth"] and prof["recommendations"]


def test_media_path_traversal_blocked(client):
    job = submit(client)
    sid = job["session_id"]
    assert client.get(f"/api/analyses/{sid}/media/..%2F..%2Fpeskill.db").status_code == 404
    assert client.get(f"/api/analyses/{sid}/media/nothing.mp4").status_code == 404


def test_bad_upload_rejected(client):
    r = client.post("/api/analyses", files={"side": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    r = client.post("/api/analyses", files={"side": ("a.npz", b"", "application/octet-stream")})
    assert r.status_code == 422
    r = client.post("/api/analyses", files={"side": ("a.npz", b"not a npz", "application/octet-stream")})
    job = wait(client, r.json()["job_id"])
    assert job["status"] == "failed" and job["error"] and job["error_code"] == "BAD_INPUT"


def test_no_stroke_reported_with_code(client, tmp_path):
    from tests.test_robustness import multi, standing
    p = tmp_path / "stand.npz"
    standing().save(p)
    r = client.post("/api/analyses", files={"side": ("stand.npz", p.read_bytes(), "application/octet-stream")},
                    data={"student_id": "S2"})
    job = wait(client, r.json()["job_id"])
    assert job["status"] == "failed" and job["error_code"] == "NO_STROKE"
    assert "拍摄建议" in job["error"]
    assert client.get("/api/students/S2").status_code == 404      # 失败的任务不建档
    # 多次击球
    p = tmp_path / "multi.npz"
    multi(3).save(p)
    r = client.post("/api/analyses", files={"side": ("multi.npz", p.read_bytes(), "application/octet-stream")})
    job = wait(client, r.json()["job_id"])
    rep = client.get(job["result_url"]).json()["report"]
    assert len(rep["strokes"]) == 3 and rep["consistency"]["n"] == 3
    assert rep["quality"]["level"] in ("ok", "warn")


def test_review_class_summary_and_calibration(client):
    assert client.post("/api/demo/populate", params={"n_students": 5, "n_weeks": 3}).json()["created"]
    cls = client.get("/api/classes").json()[0]
    summary = client.get(f"/api/classes/{cls}/summary").json()
    assert summary["n_students"] == 5 and summary["pending_reviews"] == 5
    # 复核不足时拒绝校准
    assert client.get("/api/validation/reviews").status_code == 422
    for st in summary["students"]:
        for s in client.get(f"/api/students/{st['student_id']}/sessions").json():
            r = client.post(f"/api/analyses/{s['session_id']}/reviews",
                            json={"total_override": min(100, s["total"] * 0.9 + 5), "comment": "ok"})
            assert r.status_code == 201
    summary = client.get(f"/api/classes/{cls}/summary").json()
    assert summary["pending_reviews"] == 0
    cal = client.get("/api/validation/reviews").json()
    assert cal["n"] == 15 and abs(sum(cal["weights"].values()) - 1) < 1e-6
    # 启用权重后，新的分析会用上
    assert client.put("/api/standards/forehand_clear/weights", json=cal["weights"]).status_code == 200
    assert {x["stroke"]: x["calibrated"] for x in client.get("/api/standards").json()}["forehand_clear"]
    job = submit(client, ["elbow_low"])
    rep = client.get(job["result_url"]).json()["report"]
    assert rep["calibrated_weights"] is True
    assert rep["total"] is not None and 0 <= rep["total"] <= 100
    assert all(v is not None for v in rep["phase_scores"].values())
    assert client.put("/api/standards/forehand_clear/weights", json={"bogus": 1}).status_code == 422
    client.delete("/api/standards/forehand_clear/weights")
    assert client.get("/api/standards/forehand_clear").json()["calibrated_weights"] is None


def test_icc_endpoint(client):
    r = client.post("/api/validation/icc", json={"ratings": [[5, 5.2], [3, 3.1], [6, 5.8], [2, 2.2]]})
    assert r.status_code == 200 and r.json()["icc_2_k"] > 0.9
    assert client.post("/api/validation/icc", json={"ratings": [[1, 2]]}).status_code == 422


def test_token_auth(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, api_token="secret"))
    with TestClient(app) as c:
        assert c.get("/api/standards").status_code == 401
        assert c.get("/api/standards", headers={"Authorization": "Bearer secret"}).status_code == 200
        assert c.get("/api/health").status_code == 200   # 健康检查不需要令牌


def test_web_frontend_and_lists(client):
    r = client.get("/")
    assert r.status_code == 200 and "体育技术动作智能评价系统" in r.text
    assert client.get("/js/main.js").status_code == 200
    j = client.post("/api/demo/sample", json={"flaws": ["elbow_low"], "student_id": "D1", "student_name": "示例"}).json()
    job = wait(client, j["job_id"])
    assert job["status"] == "done" and job["sample"] is True and job["student_name"] == "示例"
    rows = client.get("/api/analyses").json()
    assert rows[0]["session_id"] == job["session_id"] and rows[0]["student_name"] == "示例"
    rep = client.get(job["result_url"]).json()
    assert rep["report"]["input"]["sample"] is True and rep["student_name"] == "示例"
    assert client.get("/api/jobs").json() == []
    assert client.post("/api/demo/sample", json={"flaws": ["nope"]}).status_code == 422
