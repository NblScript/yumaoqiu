"""后端服务（FastAPI）。

启动：uvicorn peskill.api.app:app --host 0.0.0.0 --port 8000
接口文档：启动后访问 /docs
"""
from __future__ import annotations

import io
import json
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

import peskill
from peskill.analysis.standard_builder import template_path
from peskill.analysis.standards import available_strokes, load_standard
from peskill.api.config import Settings
from peskill.api.jobs import JobManager
from peskill.api import weights as weight_store
from peskill.service import VIDEO_SUFFIXES
from peskill.storage.db import Archive
from peskill.tracking.profile import student_profile

log = logging.getLogger("peskill.api")
WEB_DIR = Path(__file__).resolve().parent.parent / "webapp"
MEDIA_TYPES = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".json": "application/json", ".npz": "application/octet-stream"}


# ---------------------------------------------------------------- 数据模型
class StudentIn(BaseModel):
    id: str = Field(..., min_length=1, max_length=64, description="学号")
    name: str = ""
    class_name: str = ""
    handedness: str = Field("right", pattern="^(right|left)$")


class ReviewIn(BaseModel):
    reviewer: str = Field("教师", max_length=64)
    total_override: float | None = Field(None, ge=0, le=100, description="复核后的总分")
    comment: str = ""


class SampleIn(BaseModel):
    flaws: list[str] = Field(default_factory=list, description="合成动作里要带的问题，留空则随机两个")
    student_id: str | None = None
    student_name: str = ""
    class_name: str = ""


class IccIn(BaseModel):
    ratings: list[list[float]] = Field(..., description="每行一段视频，每列一名教师的评分")


# ---------------------------------------------------------------- 应用
def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()
    for d in (s.data_dir, s.uploads_dir, s.analyses_dir):
        d.mkdir(parents=True, exist_ok=True)
    archive = Archive(s.db_path)
    jobs = JobManager(s, archive)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jobs.start()
        yield
        jobs.stop()

    app = FastAPI(title="基于视觉姿态比对的体育技术动作智能评价系统 API", version=peskill.__version__, lifespan=lifespan,
                  description="动作诊断、个人技能档案、教师复核与评分校准。视频分析为异步任务：先提交，再查询进度。")
    app.state.settings, app.state.archive, app.state.jobs = s, archive, jobs
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])

    def auth(request: Request) -> None:
        if s.api_token and request.headers.get("authorization") != f"Bearer {s.api_token}":
            raise HTTPException(401, "缺少或错误的访问令牌")

    deps = [Depends(auth)]

    # ---------------- 基本信息 ----------------
    @app.get("/api/health", tags=["系统"])
    def health():
        from peskill.models import MODEL_DIR
        model_ready = Path(s.pose_model).exists() or (MODEL_DIR / f"pose_landmarker_{s.pose_model}.task").exists()
        return {"status": "ok", "version": peskill.__version__, "pose_model": s.pose_model,
                "pose_model_ready": model_ready,
                "racket_model_ready": bool(s.racket_model and Path(s.racket_model).exists()),
                "template_ready": {k: template_path(k).exists() for k in available_strokes()},
                "queued": len(archive.jobs("queued")),
                "running": len(archive.jobs("running"))}

    @app.get("/api/standards", tags=["技术标准"], dependencies=deps)
    def list_standards():
        out = []
        for k in available_strokes():
            std = load_standard(k)
            out.append({"stroke": k, "name": std.name, "version": std.version, "status": std.status,
                        "calibrated": weight_store.load(s, k) is not None})
        return out

    @app.get("/api/standards/{stroke}", tags=["技术标准"], dependencies=deps)
    def get_standard(stroke: str):
        std = _standard(stroke)
        cal = weight_store.load(s, stroke)
        return {"stroke": std.stroke, "name": std.name, "version": std.version, "status": std.status,
                "phase_weights": std.phase_weights, "calibrated_weights": cal,
                "indicators": [{"id": i.id, "name": i.name, "phase": i.phase, "unit": i.unit,
                                "range": list(i.range), "tolerance": i.tolerance, "weight": i.weight,
                                "requires": i.requires, "errors": i.errors} for i in std.indicators]}

    # ---------------- 动作分析（异步任务） ----------------
    @app.post("/api/analyses", status_code=202, tags=["动作分析"], dependencies=deps)
    async def submit_analysis(
        side: UploadFile = File(..., description="侧面机位视频，或客户端提取好的关键点 .npz"),
        back: UploadFile | None = File(None, description="身后机位视频（可选）"),
        stroke: str = Form("forehand_clear"),
        handedness: str = Form("right"),
        student_id: str | None = Form(None),
        student_name: str = Form(""),
        class_name: str = Form(""),
        landing_depth: float | None = Form(None, description="落点深度：离网距离 ÷ 半场长度"),
        capture_fps: float | None = Form(None, description="慢动作视频的真实拍摄帧率，如 240"),
        day: str | None = Form(None, description="测评日期 YYYY-MM-DD，默认今天"),
        shuttle_track: UploadFile | None = File(None, description="羽毛球轨迹 CSV（TrackNet 输出：Frame, Visibility, X, Y）"),
        court_corners: str | None = Form(None, description='轨迹画面中对方半场 4 个角点（像素），JSON：'
                                         '[[网左x,y],[网右x,y],[底线右x,y],[底线左x,y]]'),
    ):
        _standard(stroke)
        if handedness not in ("right", "left"):
            raise HTTPException(422, "handedness 只能是 right 或 left")
        corners = None
        if court_corners:
            try:
                corners = json.loads(court_corners)
                assert len(corners) == 4 and all(len(c) == 2 for c in corners)
                corners = [[float(x), float(y)] for x, y in corners]
            except Exception:
                raise HTTPException(422, "court_corners 应为 4 个点的 JSON，如 [[100,50],[500,50],[600,400],[0,400]]")
        if shuttle_track is not None and Path(shuttle_track.filename or "").suffix.lower() != ".csv":
            raise HTTPException(415, "羽毛球轨迹应为 .csv 文件")
        up_dir = s.uploads_dir / uuid.uuid4().hex[:12]
        up_dir.mkdir(parents=True)
        try:
            side_path = await _save_upload(side, up_dir / ("side" + _suffix(side)), s.max_upload_mb)
            back_path = await _save_upload(back, up_dir / ("back" + _suffix(back)), s.max_upload_mb) if back else None
            track_path = (await _save_upload(shuttle_track, up_dir / "track.csv", 20)) if shuttle_track else None
        except HTTPException:
            shutil.rmtree(up_dir, ignore_errors=True)
            raise
        params = {"side": str(side_path), "back": str(back_path) if back_path else None, "stroke": stroke,
                  "handedness": handedness, "student_id": student_id, "student_name": student_name,
                  "class_name": class_name, "landing_depth": landing_depth, "capture_fps": capture_fps,
                  "side_name": side.filename, "back_name": back.filename if back else None,
                  "day": day, "weights": weight_store.load(s, stroke),
                  "shuttle_track": str(track_path) if track_path else None, "court_corners": corners}
        job_id = jobs.submit_analysis(params)
        return {"job_id": job_id, "status": "queued", "status_url": f"/api/jobs/{job_id}"}

    @app.get("/api/jobs/{job_id}", tags=["动作分析"], dependencies=deps)
    def get_job(job_id: str):
        row = archive.job(job_id)
        if row is None:
            raise HTTPException(404, "任务不存在")
        out = {k: row[k] for k in ("id", "kind", "status", "progress", "message", "error", "error_code",
                                   "session_id", "created", "started", "finished")}
        pr = json.loads(row["params"] or "{}")
        out.update(student_id=pr.get("student_id"), student_name=pr.get("student_name"), stroke=pr.get("stroke"),
                   side_name=pr.get("side_name"), sample=bool(pr.get("sample")))
        if row["session_id"]:
            out["result_url"] = f"/api/analyses/{row['session_id']}"
        return out

    @app.get("/api/analyses", tags=["动作分析"], dependencies=deps)
    def list_analyses(limit: int = 40, student_id: str | None = None):
        """最近的测评记录，新的在前（前端侧边栏用）。"""
        names = {k: load_standard(k).name for k in available_strokes()}
        return [{"session_id": r["id"], "student_id": r["student_id"], "student_name": r["student_name"],
                 "class_name": r["class_name"], "day": r["day"], "stroke": r["stroke"],
                 "stroke_name": names.get(r["stroke"], r["stroke"]), "total": r["total"],
                 "reviewed_total": r["reviewed_total"]}
                for r in archive.recent_sessions(min(max(limit, 1), 200), student_id)]

    @app.get("/api/jobs", tags=["动作分析"], dependencies=deps)
    def list_jobs(active: bool = True):
        """进行中的分析任务（active=false 时返回最近 200 个任务）。"""
        rows = archive.jobs("queued") + archive.jobs("running") if active else archive.jobs()
        out = []
        for r in rows:
            p = json.loads(r["params"] or "{}")
            out.append({"id": r["id"], "status": r["status"], "progress": r["progress"], "message": r["message"],
                        "error_code": r["error_code"], "session_id": r["session_id"], "created": r["created"],
                        "student_id": p.get("student_id"), "student_name": p.get("student_name"),
                        "stroke": p.get("stroke")})
        return out

    @app.get("/api/analyses/{session_id}", tags=["动作分析"], dependencies=deps)
    def get_analysis(session_id: int):
        row = _session(session_id)
        rep = json.loads(row["report_json"])
        media = {k: f"/api/analyses/{session_id}/media/{v}" for k, v in rep.get("media", {}).items()}
        st = archive.student(row["student_id"]) if row["student_id"] else None
        return {"session_id": session_id, "student_id": row["student_id"], "day": row["day"],
                "student_name": st["name"] if st else None, "class_name": st["class_name"] if st else None,
                "reviews": [dict(r) for r in archive.reviews(session_id)], "media_urls": media, "report": rep}

    @app.get("/api/analyses/{session_id}/text", response_class=PlainTextResponse, tags=["动作分析"],
             dependencies=deps)
    def get_analysis_text(session_id: int):
        from peskill.feedback.report import render_text
        return render_text(json.loads(_session(session_id)["report_json"]))

    @app.get("/api/analyses/{session_id}/media/{name}", tags=["动作分析"], dependencies=deps)
    def get_media(session_id: int, name: str):
        row = _session(session_id)
        base = Path(row["media_dir"] or "")
        path = (base / name).resolve()
        if not row["media_dir"] or base.resolve() not in path.parents or not path.is_file():
            raise HTTPException(404, "文件不存在")
        return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix, "application/octet-stream"))

    @app.post("/api/analyses/{session_id}/reviews", status_code=201, tags=["教师复核"], dependencies=deps)
    def add_review(session_id: int, body: ReviewIn):
        _session(session_id)
        rid = archive.add_review(session_id, body.reviewer, body.total_override, body.comment)
        return {"id": rid, "session_id": session_id}

    # ---------------- 学生与档案 ----------------
    @app.post("/api/students", status_code=201, tags=["学生档案"], dependencies=deps)
    def upsert_student(body: StudentIn):
        archive.upsert_student(body.id, body.name, body.class_name, body.handedness)
        return dict(archive.student(body.id))

    @app.get("/api/students", tags=["学生档案"], dependencies=deps)
    def list_students(class_name: str | None = None):
        return [dict(r) for r in archive.students(class_name)]

    @app.get("/api/students/{sid}", tags=["学生档案"], dependencies=deps)
    def get_student(sid: str):
        return dict(_student(sid))

    @app.get("/api/students/{sid}/sessions", tags=["学生档案"], dependencies=deps)
    def student_sessions(sid: str, stroke: str | None = None):
        _student(sid)
        return [{"session_id": r["id"], "day": r["day"], "stroke": r["stroke"], "total": r["total"],
                 "coverage": r["coverage"], "reviewed_total": r["reviewed_total"]}
                for r in archive.sessions(sid, stroke)]

    @app.get("/api/students/{sid}/profile", tags=["学生档案"], dependencies=deps)
    def get_profile(sid: str, stroke: str = "forehand_clear"):
        _student(sid)
        _standard(stroke)
        return student_profile(archive, sid, stroke)

    # ---------------- 班级 ----------------
    @app.get("/api/classes", tags=["班级"], dependencies=deps)
    def list_classes():
        return archive.classes()

    @app.get("/api/classes/{class_name}/summary", tags=["班级"], dependencies=deps)
    def class_summary(class_name: str, stroke: str = "forehand_clear"):
        std = _standard(stroke)
        names = {i.id: i.name for i in std.indicators}
        rows = []
        for st in archive.students(class_name):
            ss = archive.sessions(st["id"], stroke)
            if not ss:
                continue
            rows.append({"student_id": st["id"], "name": st["name"], "n_sessions": len(ss),
                         "first_total": ss[0]["total"], "latest_total": ss[-1]["total"],
                         "improvement": None if ss[0]["total"] is None or ss[-1]["total"] is None
                         else round(ss[-1]["total"] - ss[0]["total"], 1),
                         "latest_session_id": ss[-1]["id"], "latest_reviewed_total": ss[-1]["reviewed_total"]})
        latest = [r["latest_total"] for r in rows if r["latest_total"] is not None]
        imp = [r["improvement"] for r in rows if r["improvement"] is not None]
        return {"class_name": class_name, "stroke": stroke, "n_students": len(rows),
                "mean_latest": round(float(np.mean(latest)), 1) if latest else None,
                "mean_improvement": round(float(np.mean(imp)), 1) if imp else None,
                "pending_reviews": sum(1 for r in rows if r["latest_reviewed_total"] is None),
                "students": rows,
                "frequent_errors": [{"indicator": r["indicator"], "name": names.get(r["indicator"], r["indicator"]),
                                     "count": r["n"]} for r in archive.class_errors(class_name, stroke)]}

    # ---------------- 评分可信度与校准 ----------------
    @app.post("/api/validation/icc", tags=["评分可信度"], dependencies=deps)
    def compute_icc(body: IccIn):
        from peskill.analysis.calibration import icc
        arr = np.array(body.ratings, float)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
            raise HTTPException(422, "至少需要 3 段视频、2 名教师的评分")
        return icc(arr)

    @app.post("/api/validation/calibrate", tags=["评分可信度"], dependencies=deps)
    async def calibrate_csv(file: UploadFile = File(..., description="CSV：group、expert、s_<指标编号>"),
                            stroke: str = Form("forehand_clear"), lam: float = Form(1.0)):
        import pandas as pd
        std = _standard(stroke)
        df = pd.read_csv(io.BytesIO(await file.read()))
        ids = [i.id for i in std.indicators]
        missing = [c for c in ["group", "expert"] + [f"s_{i}" for i in ids] if c not in df.columns]
        if missing:
            raise HTTPException(422, f"CSV 缺少列：{', '.join(missing)}")
        return _calibrate(std, df[[f"s_{i}" for i in ids]].to_numpy(float), df["expert"].to_numpy(float),
                          df["group"].to_numpy(), lam)

    @app.get("/api/validation/reviews", tags=["评分可信度"], dependencies=deps)
    def calibrate_from_reviews(stroke: str = "forehand_clear", lam: float = 1.0):
        """用系统中已有的教师复核分校准权重（人机协同：复核越多，评分越准）。"""
        std = _standard(stroke)
        rows = [r for r in archive.reviewed_pairs(stroke) if r["total_override"] is not None]
        if len(rows) < 10:
            raise HTTPException(422, f"教师复核记录不足：现有 {len(rows)} 条，至少需要 10 条")
        S, y, g = [], [], []
        for r in rows:
            rep = json.loads(r["report_json"])
            sc = {i["id"]: i["score"] for i in rep["indicators"]}
            S.append([np.nan if sc.get(i.id) is None else sc[i.id] for i in std.indicators])
            y.append(r["total_override"])
            g.append(r["student_id"] or f"anon{r['id']}")
        return _calibrate(std, np.array(S, float), np.array(y, float), np.array(g), lam)

    @app.put("/api/standards/{stroke}/weights", tags=["技术标准"], dependencies=deps)
    def apply_weights(stroke: str, weights: dict[str, float]):
        """启用校准后的指标权重，之后提交的分析都会使用。"""
        std = _standard(stroke)
        unknown = set(weights) - {i.id for i in std.indicators}
        if unknown:
            raise HTTPException(422, f"未知指标：{', '.join(sorted(unknown))}")
        if any(v < 0 for v in weights.values()):
            raise HTTPException(422, "权重不能为负")
        weight_store.save(s, stroke, weights)
        return {"stroke": stroke, "weights": weights}

    @app.delete("/api/standards/{stroke}/weights", tags=["技术标准"], dependencies=deps)
    def reset_weights(stroke: str):
        _standard(stroke)
        weight_store.clear(s, stroke)
        return {"stroke": stroke, "weights": None}

    # ---------------- 演示数据 ----------------
    @app.post("/api/demo/populate", tags=["系统"], dependencies=deps)
    def populate_demo(n_students: int = 10, n_weeks: int = 8):
        if not s.enable_demo:
            raise HTTPException(403, "演示数据功能已关闭")
        from peskill.data.demo import populate_demo as pop
        name = "演示班级（合成数据）"
        if archive.students(name):
            return {"class_name": name, "created": False}
        pop(archive, n_students, n_weeks, class_name=name)
        return {"class_name": name, "created": True}

    @app.post("/api/demo/sample", status_code=202, tags=["系统"], dependencies=deps)
    def analyze_sample(body: SampleIn):
        """用合成的示例动作（不是真人视频）跑一次完整分析，方便体验。"""
        if not s.enable_demo:
            raise HTTPException(403, "演示数据功能已关闭")
        from peskill.data.synthetic import FLAWS, SynthConfig, generate
        unknown = set(body.flaws) - set(FLAWS)
        if unknown:
            raise HTTPException(422, f"未知的动作问题：{', '.join(sorted(unknown))}")
        rng = np.random.default_rng()
        flaws = tuple(body.flaws) if body.flaws else tuple(rng.choice(list(FLAWS), size=2, replace=False))
        seq, _ = generate(SynthConfig(fps=240, flaws=flaws, seed=int(rng.integers(1 << 30)), skill=0.5))
        up_dir = s.uploads_dir / uuid.uuid4().hex[:12]
        up_dir.mkdir(parents=True)
        seq.save(up_dir / "side.npz")
        params = {"side": str(up_dir / "side.npz"), "back": None, "stroke": "forehand_clear", "handedness": "right",
                  "student_id": body.student_id, "student_name": body.student_name, "class_name": body.class_name,
                  "landing_depth": None, "capture_fps": None, "day": None,
                  "weights": weight_store.load(s, "forehand_clear"), "sample": True}
        job_id = jobs.submit_analysis(params)
        return {"job_id": job_id, "status": "queued", "flaws": list(flaws), "status_url": f"/api/jobs/{job_id}"}

    # ---------------- 网页前端 ----------------
    if WEB_DIR.exists():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

    # ---------------- 工具函数 ----------------
    def _standard(stroke: str):
        if stroke not in available_strokes():
            raise HTTPException(404, f"没有这个动作的技术标准：{stroke}")
        return load_standard(stroke)

    def _session(session_id: int):
        row = archive.session(session_id)
        if row is None:
            raise HTTPException(404, "测评记录不存在")
        return row

    def _student(sid: str):
        row = archive.student(sid)
        if row is None:
            raise HTTPException(404, "学生不存在")
        return row

    def _calibrate(std, S, y, groups, lam):
        from peskill.analysis.calibration import fit_weights, group_cv
        ids = [i.id for i in std.indicators]
        w0 = np.array([i.weight for i in std.indicators])
        if len(np.unique(groups)) < 3:
            raise HTTPException(422, "至少需要 3 名不同学生的数据才能做交叉验证")
        cv = group_cv(S, y, groups, ids, w0, lam)
        cal = fit_weights(S, y, ids, w0, lam)
        return {"stroke": std.stroke, "n": int(len(y)), "cross_validation": cv, "weights": cal.as_dict(),
                "note": "确认交叉验证结果优于校准前后，可通过 PUT /api/standards/{stroke}/weights 启用这组权重"}

    return app


def _suffix(f: UploadFile | None) -> str:
    suf = Path(f.filename or "").suffix.lower() if f else ""
    if suf not in VIDEO_SUFFIXES | {".npz"}:
        raise HTTPException(415, f"不支持的文件类型：{suf or '无扩展名'}（支持 mp4/mov/avi/m4v/mkv/webm 视频或 .npz）")
    return suf


async def _save_upload(f: UploadFile, dest: Path, max_mb: int) -> Path:
    size, limit = 0, max_mb * 1024 * 1024
    with dest.open("wb") as out:
        while chunk := await f.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"文件超过 {max_mb} MB")
            out.write(chunk)
    if size == 0:
        raise HTTPException(422, "上传的文件是空的")
    return dest


def __getattr__(name: str):
    """uvicorn peskill.api.app:app 时才创建应用，避免导入模块就产生数据目录。"""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
