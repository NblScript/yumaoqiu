"""诊断报告：把结构化评分结果转成学生能看懂的文字。

所有结论都来自"证据帧—指标值—诊断结论"证据链，文字只做表述，不新增判断。
"""
from __future__ import annotations


def _fmt_range(r: list[float], unit: str) -> str:
    return f"{r[0]:g}～{r[1]:g}{unit}"


def render_text(report: dict, max_issues: int = 3) -> str:
    lines = [f"【{report['stroke_name']}】技术诊断报告",
             f"总分：{report['total']}（可测指标覆盖率 {report['coverage'] * 100:.0f}%）"]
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
        lines.append(f"{i}. {it['phase_name']}阶段：{it['name']}{t}")
        lines.append(f"   测量值 {it['value']}{it['unit']}，合理区间 {_fmt_range(it['range'], it['unit'])}")
        if it.get("cause"):
            lines.append(f"   原因：{it['cause']}")
        if it.get("drill"):
            lines.append(f"   练习：{it['drill']}")
    missing = [x["name"] for x in report["indicators"] if x["status"] == "不可测"]
    if missing:
        lines.append("本次未能测量：" + "、".join(missing) + "（需要对应的数据或模型）")
    if "阈值待" in report.get("standard_status", ""):
        lines.append(f"注：技术标准为 {report['standard_version']} 版，{report['standard_status']}。")
    return "\n".join(lines)


def _phase_names(report: dict) -> dict[str, float]:
    names = {"backswing": "引拍", "acceleration": "挥拍加速", "contact": "击球",
             "follow_through": "随挥", "effect": "击球效果"}
    return {names.get(k, k): v for k, v in report["phase_scores"].items()}
