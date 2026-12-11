"""诊断报告：把结构化评分结果转成学生能看懂的文字。

所有结论都来自"证据帧—指标值—诊断结论"证据链，文字只做表述，不新增判断。
"""
from __future__ import annotations


def _fmt_range(r: list[float], unit: str) -> str:
    return f"{r[0]:g}～{r[1]:g}{unit}"


def render_text(report: dict, max_issues: int = 3) -> str:
    lines = [f"【{report['stroke_name']}】技术诊断报告"]
    q = [it for it in (report.get("quality") or {}).get("items", []) if it["level"] in ("error", "warn")]
    if q:
        lines.append("拍摄与识别提示：")
        lines += [f"  ! {it['message']}{(' ' + it['hint']) if it.get('hint') else ''}" for it in q]
    lines.append(f"总分：{report['total']}（可测指标覆盖率 {report['coverage'] * 100:.0f}%）")
    strokes = report.get("strokes") or []
    if len(strokes) > 1:
        main = next((s for s in strokes if s.get("main")), strokes[0])
        lines.append(f"本段视频共 {len(strokes)} 次击球，各次总分：" + "、".join(str(s["total"]) for s in strokes)
                     + f"；以下为总分居中的第 {main['index']} 次。")
        cons = report.get("consistency") or {}
        rec = cons.get("recurring_issues") or []
        if rec:
            lines.append("稳定出现的问题（半数以上击球都有）：" + "、".join(f"{r['name']}（{r['count']}/{cons['n']} 次）" for r in rec))
    ph = "，".join(f"{p}{s}" for p, s in _phase_names(report).items())
    if ph:
        lines.append(f"分阶段得分：{ph}")
    issues = report["issues"][:max_issues]
    if not issues:
        lines.append("各项可测指标均在合理区间内，继续保持。")
    for i, it in enumerate(issues, 1):
        t = ""
        if it["evidence_frame"] is not None:
            t = f"（第 {it['evidence_frame']} 帧，约 {it['evidence_frame'] / report['fps']:.2f} 秒）"
        lc = "【可信度较低】" if it.get("low_confidence") else ""
        lines.append(f"{i}. {it['phase_name']}阶段：{it['name']}{t}{lc}")
        lines.append(f"   测量值 {it['value']}{it['unit']}，合理区间 {_fmt_range(it['range'], it['unit'])}")
        if it.get("cause"):
            lines.append(f"   原因：{it['cause']}")
        if it.get("drill"):
            lines.append(f"   练习：{it['drill']}")
    missing = [x for x in report["indicators"] if x["status"] == "不可测"]
    if missing:
        lines.append("本次未能测量：" + "、".join(f"{x['name']}（{_why(x)}）" for x in missing))
    if "阈值待" in report.get("standard_status", ""):
        lines.append(f"注：技术标准为 {report['standard_version']} 版，{report['standard_status']}。")
    return "\n".join(lines)


def _why(ind: dict) -> str:
    note = ind.get("note") or ""
    for key in ("不足以测量时间", "被遮挡", "需要"):
        if key in note:
            part = next((p for p in note.split("；") if key in p), note)
            return part
    return note or "缺少数据"


def _phase_names(report: dict) -> dict[str, float]:
    names = {"backswing": "引拍", "acceleration": "挥拍加速", "contact": "击球",
             "follow_through": "随挥", "effect": "击球效果"}
    return {names.get(k, k): v for k, v in report["phase_scores"].items()}
