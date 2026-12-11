"""个人技能档案：SQLite 存储学生、测评记录、指标结果和教师复核。"""
from __future__ import annotations

import json
import sqlite3
from datetime import date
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
    session_id INTEGER REFERENCES sessions(id), reviewer TEXT, total_override REAL, comment TEXT,
    created TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class Archive:
    def __init__(self, path: str | Path = "data/peskill.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def upsert_student(self, sid: str, name: str = "", class_name: str = "", handedness: str = "right") -> None:
        self.conn.execute("INSERT INTO students VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                          "name=excluded.name, class_name=excluded.class_name, handedness=excluded.handedness",
                          (sid, name, class_name, handedness))
        self.conn.commit()

    def add_session(self, sid: str, report: dict, day: str | None = None, media_dir: str = "") -> int:
        day = day or date.today().isoformat()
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

    def add_review(self, session_id: int, reviewer: str, total_override: float | None, comment: str = "") -> None:
        self.conn.execute("INSERT INTO reviews (session_id, reviewer, total_override, comment) VALUES (?,?,?,?)",
                          (session_id, reviewer, total_override, comment))
        self.conn.commit()

    # ---- 查询 ----
    def students(self, class_name: str | None = None) -> list[sqlite3.Row]:
        q, a = "SELECT * FROM students", ()
        if class_name:
            q, a = q + " WHERE class_name=?", (class_name,)
        return self.conn.execute(q + " ORDER BY id", a).fetchall()

    def classes(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT class_name FROM students ORDER BY 1")]

    def sessions(self, sid: str | None = None, stroke: str | None = None) -> list[sqlite3.Row]:
        q = ("SELECT s.*, (SELECT total_override FROM reviews r WHERE r.session_id=s.id "
             "ORDER BY r.created DESC LIMIT 1) AS reviewed_total FROM sessions s WHERE 1=1")
        a: list = []
        if sid:
            q += " AND student_id=?"; a.append(sid)
        if stroke:
            q += " AND stroke=?"; a.append(stroke)
        return self.conn.execute(q + " ORDER BY day, id", a).fetchall()

    def indicator_history(self, sid: str, stroke: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT s.day, i.indicator, i.value, i.score FROM indicator_results i JOIN sessions s "
            "ON s.id=i.session_id WHERE s.student_id=? AND s.stroke=? ORDER BY s.day, s.id",
            (sid, stroke)).fetchall()

    def class_errors(self, class_name: str, stroke: str) -> list[sqlite3.Row]:
        """班级高频错误：统计每个指标"需改进"的次数。"""
        return self.conn.execute(
            "SELECT i.indicator, COUNT(*) AS n FROM indicator_results i JOIN sessions s ON s.id=i.session_id "
            "JOIN students st ON st.id=s.student_id WHERE st.class_name=? AND s.stroke=? "
            "AND i.status='需改进' GROUP BY i.indicator ORDER BY n DESC", (class_name, stroke)).fetchall()
