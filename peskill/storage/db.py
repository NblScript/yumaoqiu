"""个人技能档案：SQLite 存储学生、测评记录、指标结果、教师复核和后台任务。

所有写操作加锁，可以被 Web 服务的多个线程共用。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id TEXT PRIMARY KEY, name TEXT, class_name TEXT, handedness TEXT DEFAULT 'right'
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT REFERENCES students(id), day TEXT, stroke TEXT,
    total REAL, coverage REAL, report_json TEXT, media_dir TEXT
);
CREATE TABLE IF NOT EXISTS indicator_results (
    session_id INTEGER REFERENCES sessions(id), indicator TEXT, value REAL, score REAL, status TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id), reviewer TEXT, total_override REAL, comment TEXT,
    created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT, status TEXT, progress REAL DEFAULT 0, message TEXT DEFAULT '',
    error TEXT, error_code TEXT, params TEXT, session_id INTEGER,
    created TEXT, started TEXT, finished TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_student ON sessions(student_id, stroke);
CREATE INDEX IF NOT EXISTS idx_ind_session ON indicator_results(session_id);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Archive:
    def __init__(self, path: str | Path = "data/peskill.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        # v0.2 早期的 jobs 表没有 error_code 列
        if "error_code" not in [r[1] for r in self.conn.execute("PRAGMA table_info(jobs)")]:
            self.conn.execute("ALTER TABLE jobs ADD COLUMN error_code TEXT")
        # v0.1 的 reviews 表没有 id 列
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(reviews)")]
        if "id" not in cols:
            self.conn.executescript("""
                ALTER TABLE reviews RENAME TO reviews_old;
                CREATE TABLE reviews (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, reviewer TEXT,
                    total_override REAL, comment TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
                INSERT INTO reviews (session_id, reviewer, total_override, comment, created)
                    SELECT session_id, reviewer, total_override, comment, created FROM reviews_old;
                DROP TABLE reviews_old;""")

    def _write(self, sql: str, args=()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def _read(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    # ---------------- 学生 ----------------
    def upsert_student(self, sid: str, name: str = "", class_name: str = "", handedness: str = "right") -> None:
        self._write("INSERT INTO students VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                    "name=COALESCE(NULLIF(excluded.name,''), students.name), "
                    "class_name=COALESCE(NULLIF(excluded.class_name,''), students.class_name), "
                    "handedness=excluded.handedness", (sid, name, class_name, handedness))

    def student(self, sid: str) -> sqlite3.Row | None:
        rows = self._read("SELECT * FROM students WHERE id=?", (sid,))
        return rows[0] if rows else None

    def students(self, class_name: str | None = None) -> list[sqlite3.Row]:
        if class_name:
            return self._read("SELECT * FROM students WHERE class_name=? ORDER BY id", (class_name,))
        return self._read("SELECT * FROM students ORDER BY id")

    def classes(self) -> list[str]:
        return [r[0] for r in self._read("SELECT DISTINCT class_name FROM students WHERE class_name IS NOT NULL "
                                         "AND class_name != '' ORDER BY 1")]

    # ---------------- 测评 ----------------
    def add_session(self, sid: str | None, report: dict, day: str | None = None, media_dir: str = "") -> int:
        day = day or date.today().isoformat()
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO sessions (student_id, day, stroke, total, coverage, report_json, media_dir) "
                "VALUES (?,?,?,?,?,?,?)",
                (sid, day, report["stroke"], report["total"], report["coverage"],
                 json.dumps(report, ensure_ascii=False), media_dir))
            session_id = cur.lastrowid
            self.conn.executemany("INSERT INTO indicator_results VALUES (?,?,?,?,?)",
                                  [(session_id, i["id"], i["value"], i["score"], i["status"])
                                   for i in report["indicators"]])
            self.conn.commit()
        return session_id

    def session(self, session_id: int) -> sqlite3.Row | None:
        rows = self._read("SELECT * FROM sessions WHERE id=?", (session_id,))
        return rows[0] if rows else None

    def sessions(self, sid: str | None = None, stroke: str | None = None) -> list[sqlite3.Row]:
        q = ("SELECT s.*, (SELECT total_override FROM reviews r WHERE r.session_id=s.id "
             "ORDER BY r.id DESC LIMIT 1) AS reviewed_total FROM sessions s WHERE 1=1")
        a: list = []
        if sid:
            q += " AND student_id=?"; a.append(sid)
        if stroke:
            q += " AND stroke=?"; a.append(stroke)
        return self._read(q + " ORDER BY day, id", a)

    def recent_sessions(self, limit: int = 40, student_id: str | None = None) -> list[sqlite3.Row]:
        """最近的测评（含学生姓名、班级和最新复核分），新的在前。"""
        q = ("SELECT s.id, s.student_id, s.day, s.stroke, s.total, s.coverage, st.name AS student_name, "
             "st.class_name, (SELECT total_override FROM reviews r WHERE r.session_id=s.id "
             "ORDER BY r.id DESC LIMIT 1) AS reviewed_total FROM sessions s "
             "LEFT JOIN students st ON st.id=s.student_id")
        a: list = []
        if student_id:
            q += " WHERE s.student_id=?"; a.append(student_id)
        return self._read(q + " ORDER BY s.day DESC, s.id DESC LIMIT ?", a + [limit])

    def indicator_history(self, sid: str, stroke: str) -> list[sqlite3.Row]:
        return self._read(
            "SELECT s.day, i.indicator, i.value, i.score FROM indicator_results i JOIN sessions s "
            "ON s.id=i.session_id WHERE s.student_id=? AND s.stroke=? ORDER BY s.day, s.id", (sid, stroke))

    def class_errors(self, class_name: str, stroke: str) -> list[sqlite3.Row]:
        """班级高频错误：统计每个指标"需改进"的次数。"""
        return self._read(
            "SELECT i.indicator, COUNT(*) AS n FROM indicator_results i JOIN sessions s ON s.id=i.session_id "
            "JOIN students st ON st.id=s.student_id WHERE st.class_name=? AND s.stroke=? "
            "AND i.status='需改进' GROUP BY i.indicator ORDER BY n DESC", (class_name, stroke))

    # ---------------- 复核 ----------------
    def add_review(self, session_id: int, reviewer: str, total_override: float | None, comment: str = "") -> int:
        return self._write("INSERT INTO reviews (session_id, reviewer, total_override, comment) VALUES (?,?,?,?)",
                           (session_id, reviewer, total_override, comment)).lastrowid

    def reviews(self, session_id: int) -> list[sqlite3.Row]:
        return self._read("SELECT * FROM reviews WHERE session_id=? ORDER BY id", (session_id,))

    def reviewed_pairs(self, stroke: str) -> list[sqlite3.Row]:
        """有教师复核的测评：用于用复核数据校准评分权重。"""
        return self._read(
            "SELECT s.id, s.student_id, s.report_json, r.total_override FROM sessions s JOIN reviews r "
            "ON r.session_id=s.id WHERE s.stroke=? AND r.id=(SELECT MAX(id) FROM reviews WHERE session_id=s.id)",
            (stroke,))

    # ---------------- 后台任务 ----------------
    def create_job(self, job_id: str, kind: str, params: dict) -> None:
        self._write("INSERT INTO jobs (id, kind, status, params, created) VALUES (?,?,?,?,?)",
                    (job_id, kind, "queued", json.dumps(params, ensure_ascii=False), _now()))

    def update_job(self, job_id: str, **fields) -> None:
        if fields.get("status") == "running":
            fields.setdefault("started", _now())
        if fields.get("status") in ("done", "failed"):
            fields.setdefault("finished", _now())
        keys = ", ".join(f"{k}=?" for k in fields)
        self._write(f"UPDATE jobs SET {keys} WHERE id=?", (*fields.values(), job_id))

    def job(self, job_id: str) -> sqlite3.Row | None:
        rows = self._read("SELECT * FROM jobs WHERE id=?", (job_id,))
        return rows[0] if rows else None

    def jobs(self, status: str | None = None) -> list[sqlite3.Row]:
        if status:
            return self._read("SELECT * FROM jobs WHERE status=? ORDER BY created", (status,))
        return self._read("SELECT * FROM jobs ORDER BY created DESC LIMIT 200")
