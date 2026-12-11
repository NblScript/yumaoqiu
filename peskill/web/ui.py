"""Web 界面的视觉组件：配色、全局样式、挥拍时间线、状态标签、图表。

视觉取自羽毛球场：场地绿为主色，场线白为界线，羽毛黄标出“要改的地方”。
"""
from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

COURT = "#17624A"      # 场地绿
COURT_DARK = "#0F4634"
LINE = "#FFFFFF"       # 场线白
INK = "#1D2B36"        # 正文
MUTED = "#5E6E78"
BG = "#F1F5F3"
SURFACE = "#FFFFFF"
SHUTTLE = "#E3A008"    # 羽毛黄：问题位置、理想自我
CLAY = "#C4513B"       # 需改进
GREY = "#9AA6AD"

STATUS_COLOR = {"达标": COURT, "接近": SHUTTLE, "需改进": CLAY, "不可测": GREY}
PHASE_LABEL = {"preparation": "准备", "backswing": "引拍", "acceleration": "挥拍加速", "contact": "击球",
               "follow_through": "随挥", "effect": "击球效果"}

CSS = f"""
<style>
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans SC", "Source Han Sans SC",
               system-ui, sans-serif !important;
}}
[data-testid="stAppViewContainer"] {{ background: {BG}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: 0; }}
h1 {{ font-size: 1.9rem !important; font-weight: 700 !important; }}
h2 {{ font-size: 1.35rem !important; font-weight: 650 !important; margin-top: .6rem; }}
h3 {{ font-size: 1.08rem !important; font-weight: 650 !important; }}
p, li {{ color: {INK}; line-height: 1.7; }}

/* 侧边栏：一块场地 */
[data-testid="stSidebar"] {{ background: {COURT}; border-right: 3px solid {LINE}; }}
[data-testid="stSidebar"] * {{ color: #EAF3EF !important; }}
[data-testid="stSidebarNav"] a {{ border-radius: 6px; }}
[data-testid="stSidebarNav"] a:hover {{ background: rgba(255,255,255,.10); }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: rgba(255,255,255,.18); }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ font-weight: 650; color: #fff !important; }}
[data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255,255,255,.25); }}
header [data-testid="stSidebarNavSeparator"] {{ display:none; }}

/* 指标卡 */
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid #DCE5E1; border-radius: 10px;
  padding: 14px 18px; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .86rem; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-size: 1.7rem; font-variant-numeric: tabular-nums; }}

/* 按钮 */
.stButton > button[kind="primary"], .stDownloadButton > button, .stFormSubmitButton > button {{
  background: {COURT}; border-color: {COURT}; color: #fff; border-radius: 8px; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{ background: {COURT_DARK};
  border-color: {COURT_DARK}; color: #fff; }}
.stButton > button[kind="primary"] *, .stDownloadButton > button *, .stFormSubmitButton > button * {{
  color: #fff !important; }}
.stButton > button {{ border-radius: 8px; }}
:focus-visible {{ outline: 3px solid {SHUTTLE} !important; outline-offset: 2px; }}

/* 带边框容器 */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: {SURFACE}; border-radius: 10px; }}
[data-testid="stExpander"] {{ background: {SURFACE}; border-radius: 10px; }}
[data-testid="stTabs"] button[aria-selected="true"] p {{ color: {COURT}; font-weight: 650; }}

/* 自定义块 */
.pe-lead {{ color: {MUTED}; font-size: 1.02rem; max-width: 46em; margin: -.3rem 0 1.2rem; }}
.pe-chip {{ display:inline-block; padding: 1px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;
  color: #fff; vertical-align: 2px; margin-left: 6px; }}
.pe-issue {{ border-left: 5px solid {SHUTTLE}; padding: 2px 0 2px 14px; }}
.pe-issue h4 {{ margin: 0 0 4px; font-size: 1.02rem; color: {INK}; }}
.pe-issue .when {{ color: {MUTED}; font-size: .86rem; font-weight: 400; margin-left: 8px; }}
.pe-issue .val {{ font-variant-numeric: tabular-nums; color: {INK}; margin: 2px 0 6px; }}
.pe-issue .val b {{ color: {CLAY}; }}
.pe-issue dl {{ margin: 0; display: grid; grid-template-columns: 3em 1fr; gap: 4px 10px; }}
.pe-issue dt {{ color: {MUTED}; }}
.pe-issue dd {{ margin: 0; }}
.pe-note {{ color: {MUTED}; font-size: .88rem; }}
.pe-steps {{ counter-reset: s; list-style: none; padding: 0; margin: 0; display: grid;
  grid-template-columns: repeat(3, 1fr); gap: 14px; }}
.pe-steps li {{ counter-increment: s; background: {SURFACE}; border-radius: 10px; padding: 16px 18px;
  border-top: 4px solid {COURT}; }}
.pe-steps li::before {{ content: counter(s); display:inline-grid; place-items:center; width: 26px; height: 26px;
  border-radius: 50%; background: {COURT}; color:#fff; font-weight:700; margin-right: 8px; }}
.pe-steps b {{ font-size: 1.02rem; }}
.pe-steps p {{ margin: 8px 0 0; color: {MUTED}; font-size: .93rem; line-height: 1.6; }}
@media (max-width: 760px) {{ .pe-steps {{ grid-template-columns: 1fr; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def page_title(title: str, lead: str | None = None) -> None:
    st.title(title)
    if lead:
        st.html(f'<p class="pe-lead">{html.escape(lead)}</p>')


def chip(status: str) -> str:
    return f'<span class="pe-chip" style="background:{STATUS_COLOR.get(status, GREY)}">{html.escape(status)}</span>'


def _fmt(v) -> str:
    if v is None:
        return "—"
    return f"{v:.0f}" if abs(v) >= 20 else f"{v:.2f}"


def _score_fill(s: float | None) -> str:
    if s is None:
        return "#7FA595"
    if s >= 90:
        return COURT
    if s >= 75:
        return "#3F8A6E"
    if s >= 60:
        return "#B98A1E"
    return CLAY


def swing_timeline(rep: dict) -> str:
    """挥拍时间线：五个阶段按真实时长排布，颜色表示阶段得分，标出击球瞬间与问题帧。"""
    n = max(rep["n_frames"], 1)
    fps = rep["fps"]
    W, X0, X1, Y, H = 1000, 10, 990, 34, 46
    sx = lambda f: X0 + (X1 - X0) * min(max(f, 0), n) / n  # noqa: E731
    xs = [sx(it["evidence_frame"]) for it in rep["issues"][:3] if it.get("evidence_frame") is not None]
    rows_needed = max([sum(1 for q in xs[:k] if abs(q - x) < 150) for k, x in enumerate(xs)] or [0])
    height = Y + H + 40 + 22 * rows_needed
    parts = [f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="挥拍时间线" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    order = ["preparation", "backswing", "acceleration", "contact", "follow_through"]
    phases = rep["phases"]
    for key in order:
        p = phases.get(key)
        if not p:
            continue
        a, b = sx(p["start_frame"]), sx(p["end_frame"])
        if key == "contact":
            continue
        score = rep["phase_scores"].get(key)
        fill = "#CFDDD7" if key == "preparation" else _score_fill(score)
        parts.append(f'<rect x="{a:.1f}" y="{Y}" width="{max(b - a, 2):.1f}" height="{H}" fill="{fill}"/>')
        parts.append(f'<line x1="{b:.1f}" y1="{Y}" x2="{b:.1f}" y2="{Y + H}" stroke="{LINE}" stroke-width="3"/>')
        label = PHASE_LABEL[key] + ("" if score is None else f" {score:.0f}")
        color = INK if key == "preparation" else "#fff"
        if b - a > 70:
            parts.append(f'<text x="{(a + b) / 2:.1f}" y="{Y + H / 2 + 5}" text-anchor="middle" font-size="15" font-family="PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
                         f'font-weight="600" fill="{color}">{label}</text>')
    fe = sx(phases["follow_through"]["end_frame"]) if "follow_through" in phases else X1
    if X1 - fe > 2:
        parts.append(f'<rect x="{fe:.1f}" y="{Y}" width="{X1 - fe:.1f}" height="{H}" fill="#E4ECE8"/>')
    # 场线：上下边线
    parts.append(f'<rect x="{X0}" y="{Y}" width="{X1 - X0}" height="{H}" fill="none" stroke="{LINE}" stroke-width="3"/>')
    # 击球瞬间
    c = sx(rep["contact_frame"])
    parts.append(f'<line x1="{c:.1f}" y1="{Y - 14}" x2="{c:.1f}" y2="{Y + H + 6}" stroke="{INK}" stroke-width="2.5"/>')
    parts.append(f'<text x="{c:.1f}" y="{Y - 19}" text-anchor="middle" font-size="13" fill="{INK}" font-weight="600">'
                 f'击球 {rep["contact_frame"] / fps:.2f}s</text>')
    # 问题帧
    placed: list[float] = []
    for i, it in enumerate(rep["issues"][:3]):
        f = it.get("evidence_frame")
        if f is None:
            continue
        x = sx(f)
        row = sum(1 for p in placed if abs(p - x) < 150)
        placed.append(x)
        ty = Y + H + 26 + row * 22
        parts.append(f'<path d="M{x:.1f} {Y + H + 3} l7 11 h-14 z" fill="{SHUTTLE}"/>')
        anchor = "start" if x < 120 else ("end" if x > 880 else "middle")
        parts.append(f'<text x="{x:.1f}" y="{ty + 6}" text-anchor="{anchor}" font-size="13" fill="{INK}">'
                     f'{i + 1}. {html.escape(it["name"])}</text>')
    # 时间刻度
    dur = n / fps
    step = 0.25 if dur <= 2.5 else 0.5
    t = 0.0
    while t <= dur + 1e-6:
        x = X0 + (X1 - X0) * t / dur
        ta = "start" if t == 0 else "middle"
        parts.append(f'<text x="{x:.1f}" y="16" text-anchor="{ta}" font-size="11" '
                     f'fill="{MUTED}">{t:.2f}s</text>')
        t += step
    parts.append("</svg>")
    return "".join(parts)


def svg_img(svg: str) -> str:
    """把 SVG 包成 <img>，避免被 HTML 清理器去掉。"""
    import base64
    b64 = base64.b64encode(svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1).encode()).decode()
    return f'<img alt="挥拍时间线" style="width:100%;height:auto;display:block" src="data:image/svg+xml;base64,{b64}">'


def issue_card(i: int, it: dict, fps: float) -> str:
    when = "" if it.get("evidence_frame") is None else \
        f'第 {it["evidence_frame"]} 帧 · {it["evidence_frame"] / fps:.2f} 秒'
    rng = f'{it["range"][0]:g}～{it["range"][1]:g}{it["unit"]}'
    rows = ""
    if it.get("cause"):
        rows += f"<dt>原因</dt><dd>{html.escape(it['cause'])}</dd>"
    if it.get("drill"):
        rows += f"<dt>练习</dt><dd>{html.escape(it['drill'])}</dd>"
    return (f'<div class="pe-issue"><h4>{i}. {html.escape(it["phase_name"])}：{html.escape(it["name"])}'
            f'<span class="when">{when}</span></h4>'
            f'<div class="val">测量值 <b>{_fmt(it["value"])}{html.escape(it["unit"])}</b>，合理区间 {rng}</div>'
            f'<dl>{rows}</dl></div>')


def phase_bar(rep: dict) -> alt.Chart:
    df = pd.DataFrame([{"阶段": PHASE_LABEL.get(k, k), "得分": v, "序": i}
                       for i, (k, v) in enumerate(rep["phase_scores"].items())])
    base = alt.Chart(df).encode(y=alt.Y("阶段:N", sort=alt.SortField("序"), title=None),
                                x=alt.X("得分:Q", scale=alt.Scale(domain=[0, 100]), title=None))
    bars = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
        color=alt.condition(alt.datum["得分"] >= 75, alt.value(COURT), alt.value(CLAY)))
    text = base.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(text=alt.Text("得分:Q", format=".0f"))
    return (bars + text).properties(height=40 * len(df) + 10)


def hbar(data: dict[str, float], value_title: str, domain: list[float] | None = None, fmt: str = ".2f",
         color: str = COURT) -> alt.Chart:
    df = pd.DataFrame({"项": list(data), value_title: list(data.values())})
    x = alt.X(f"{value_title}:Q", title=None, scale=alt.Scale(domain=domain) if domain else alt.Undefined)
    base = alt.Chart(df).encode(y=alt.Y("项:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)), x=x)
    bars = base.mark_bar(cornerRadiusEnd=4, height=18, color=color)
    text = base.mark_text(align="left", dx=5, fontSize=12, color=INK).encode(
        text=alt.Text(f"{value_title}:Q", format=fmt))
    return (bars + text).properties(height=28 * len(df) + 10)


def growth_chart(df: pd.DataFrame) -> alt.Chart:
    """df 列：日期、总分、教师复核分（可空）。"""
    long = df.melt("日期", ["系统评分", "教师复核"], var_name="来源", value_name="分数").dropna()
    return alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2.5).encode(
        x=alt.X("日期:T", title=None, axis=alt.Axis(format="%m-%d")),
        y=alt.Y("分数:Q", scale=alt.Scale(domain=[0, 100]), title=None),
        color=alt.Color("来源:N", scale=alt.Scale(domain=["系统评分", "教师复核"], range=[COURT, SHUTTLE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["日期:T", "来源:N", "分数:Q"],
    ).properties(height=280)


def style_status_table(df: pd.DataFrame, col: str = "状态"):
    def color(v):
        c = STATUS_COLOR.get(v)
        return f"color:{c};font-weight:600" if c else ""
    return df.style.map(color, subset=[col])
