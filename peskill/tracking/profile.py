"""个人技能档案：从测评记录重建技能追踪状态、成长曲线和练习推荐。"""
from __future__ import annotations

from datetime import date

from peskill.analysis.standards import load_standard
from peskill.storage.db import Archive
from peskill.tracking.skill_tracing import SkillTracker


def _day_num(d: str) -> float:
    return float(date.fromisoformat(d).toordinal())


def build_tracker(archive: Archive, sid: str, stroke: str) -> SkillTracker:
    tr = SkillTracker()
    by_day: dict[str, dict[str, float]] = {}
    order: list[str] = []
    for r in archive.indicator_history(sid, stroke):
        key = f"{r['day']}"
        if key not in by_day:
            by_day[key] = {}; order.append(key)
        if r["score"] is not None:
            by_day[key][r["indicator"]] = r["score"]
    for d in order:
        tr.observe(_day_num(d), by_day[d])
    return tr


def student_profile(archive: Archive, sid: str, stroke: str = "forehand_clear") -> dict:
    std = load_standard(stroke)
    names = {i.id: i.name for i in std.indicators}
    weights = {i.id: i.weight * std.phase_weights.get(i.phase, 0) for i in std.indicators}
    sessions = archive.sessions(sid, stroke)
    tr = build_tracker(archive, sid, stroke)
    today = _day_num(date.today().isoformat())
    drills = {}
    for ind in std.indicators:
        for e in ind.errors.values():
            drills.setdefault(ind.id, e.get("drill", ""))
    return {
        "student_id": sid,
        "stroke": stroke,
        "growth": [{"day": s["day"], "total": s["total"], "reviewed_total": s["reviewed_total"]} for s in sessions],
        "mastery": {names.get(k, k): round(v, 3) for k, v in tr.mastery(today).items()},
        "predicted_next": {names.get(k, k): round(v, 3) for k, v in tr.predict_next(today).items()},
        "recommendations": [{"skill": names.get(k, k), "priority": round(p, 3), "drill": drills.get(k, "")}
                            for k, p in tr.recommend(weights, top=3, day=today)],
    }
