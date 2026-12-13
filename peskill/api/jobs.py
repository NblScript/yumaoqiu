"""后台任务队列：视频分析耗时较长，提交后立即返回任务编号，由后台线程依次处理。

任务状态保存在 SQLite（jobs 表），服务重启后，排队中的任务会重新入队，
运行到一半的任务标记为失败。需要多台机器时可换成 Celery/RQ，接口不变。
"""
from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from peskill.api.config import Settings
from peskill.pipeline import NoStrokeError
from peskill.service import AnalysisRequest, run
from peskill.storage.db import Archive

log = logging.getLogger("peskill.jobs")


class JobManager:
    def __init__(self, settings: Settings, archive: Archive):
        self.s = settings
        self.db = archive
        self.q: queue.Queue[str | None] = queue.Queue()
        self.threads: list[threading.Thread] = []

    # ---------------- 生命周期 ----------------
    def start(self) -> None:
        for row in self.db.jobs("running"):
            self.db.update_job(row["id"], status="failed", error="服务重启，任务中断，请重新提交")
        for row in self.db.jobs("queued"):
            self.q.put(row["id"])
        for i in range(max(1, self.s.workers)):
            t = threading.Thread(target=self._loop, name=f"peskill-worker-{i}", daemon=True)
            t.start()
            self.threads.append(t)

    def stop(self) -> None:
        for _ in self.threads:
            self.q.put(None)
        for t in self.threads:
            t.join(timeout=5)

    # ---------------- 提交 ----------------
    def submit_analysis(self, params: dict) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.db.create_job(job_id, "analysis", params)
        self.q.put(job_id)
        return job_id

    def wait(self, job_id: str, timeout: float = 60.0) -> dict:
        """（测试用）等待任务结束。"""
        import time
        end = time.time() + timeout
        while time.time() < end:
            row = self.db.job(job_id)
            if row["status"] in ("done", "failed"):
                return dict(row)
            time.sleep(0.1)
        raise TimeoutError(job_id)

    # ---------------- 执行 ----------------
    def _loop(self) -> None:
        while True:
            job_id = self.q.get()
            if job_id is None:
                return
            try:
                self._run(job_id)
            except NoStrokeError as e:   # 视频里没有可分析的击球：属于正常结果，给出原因和拍摄建议
                self._fail(job_id, "NO_STROKE", str(e), e.item.message)
            except (ValueError, FileNotFoundError, OSError) as e:
                self._fail(job_id, "BAD_INPUT", f"无法读取上传的文件：{e}", "输入文件有问题")
            except Exception as e:  # 任何异常都记录到任务上，不让线程退出
                log.exception("job %s failed", job_id)
                self._fail(job_id, "INTERNAL", f"分析过程出错：{type(e).__name__}: {e}",
                           traceback.format_exc(limit=3)[-500:])

    def _fail(self, job_id: str, code: str, error: str, message: str) -> None:
        self.db.update_job(job_id, status="failed", error=error, error_code=code, message=message)
        row = self.db.job(job_id)
        p = json.loads(row["params"]) if row else {}
        if p.get("side") and not p.get("keep_upload", False):
            shutil.rmtree(Path(p["side"]).parent, ignore_errors=True)

    def _run(self, job_id: str) -> None:
        row = self.db.job(job_id)
        p = json.loads(row["params"])
        self.db.update_job(job_id, status="running", progress=0.0, message="开始分析")
        out_dir = self.s.analyses_dir / job_id
        req = AnalysisRequest(
            side=Path(p["side"]), back=Path(p["back"]) if p.get("back") else None,
            stroke=p.get("stroke", "forehand_clear"), handedness=p.get("handedness", "right"),
            landing_depth=p.get("landing_depth"), capture_fps=p.get("capture_fps"),
            pose_model=self.s.pose_model, weights=p.get("weights"),
            shuttle_track=Path(p["shuttle_track"]) if p.get("shuttle_track") else None,
            court_corners=p.get("court_corners"), racket_model=self.s.racket_model,
        )

        def progress(frac: float, msg: str) -> None:
            self.db.update_job(job_id, progress=round(float(frac), 3), message=msg)

        result = run(req, out_dir, progress)
        sid = p.get("student_id") or None
        if sid:
            self.db.upsert_student(sid, p.get("student_name", ""), p.get("class_name", ""),
                                   result.report["input"]["handedness"])
        result.report["input"]["side_name"] = p.get("side_name")
        result.report["input"]["back_name"] = p.get("back_name")
        if p.get("sample"):
            result.report["input"]["sample"] = True      # 合成示例，不是真人视频
        session_id = self.db.add_session(sid, result.report, p.get("day"), str(out_dir))
        self.db.update_job(job_id, status="done", progress=1.0, message="完成", session_id=session_id)
        if not p.get("keep_upload", False):
            shutil.rmtree(Path(p["side"]).parent, ignore_errors=True)
