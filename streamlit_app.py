"""Web 演示界面（Streamlit）。本地运行：streamlit run streamlit_app.py"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from peskill.analysis.metrics import Context
from peskill.analysis.standards import available_strokes, load_standard
from peskill.data.synthetic import FLAWS, SynthConfig, generate
from peskill.feedback.ideal_self import UNSUPPORTED_NOTE, make_ideal
from peskill.feedback.render import render_comparison, render_overlay
from peskill.feedback.report import render_text
from dataclasses import replace

from peskill.pipeline import NoStrokeError, analyze, analyze_clip
from peskill.storage.db import Archive
from peskill.tracking.profile import student_profile

st.set_page_config(page_title="基于视觉姿态比对的体育技术动作智能评价系统", layout="wide")
DB_PATH = Path("data/app.db")
OUT = Path("data/outputs")
OUT.mkdir(parents=True, exist_ok=True)
STROKE_NAMES = {s: load_standard(s).name for s in available_strokes()}
MAX_SECONDS = 12


@st.cache_resource
def get_archive() -> Archive:
    fresh = not DB_PATH.exists()
    db = Archive(DB_PATH)
    if fresh:
        from peskill.data.demo import populate_demo
        populate_demo(db, n_students=10, n_weeks=8, class_name="演示班级（合成数据）")
    return db


@st.cache_resource
def pose_model() -> str:
    from peskill.models import ensure_pose_model
    return str(ensure_pose_model("full"))


def show_analysis(an, video_path: str | None = None, raw_seq=None, tag: str = "x", clip=None) -> dict:
    offset = clip.main_segment.start if clip is not None else 0
    rep = clip.report() if clip is not None else an.to_dict()
    for q in (rep.get("quality") or {}).get("items", []):
        (st.warning if q["level"] == "warn" else st.info)(q["message"] + (" " + q["hint"] if q.get("hint") else ""))
    if clip is not None and len(clip.strokes) > 1:
        st.write("各次击球总分：" + "、".join(f"第{s['index']}次 {s['total']}" for s in rep["strokes"]))
        rec = rep["consistency"]["recurring_issues"]
        if rec:
            st.write("稳定出现的问题：" + "、".join(f"{r['name']}（{r['count']}/{len(clip.strokes)} 次）" for r in rec))
    c1, c2, c3 = st.columns(3)
    c1.metric("总分", rep["total"])
    c2.metric("可测指标覆盖率", f"{rep['coverage'] * 100:.0f}%")
    c3.metric("击球帧", f"第 {rep['contact_frame']} 帧（{rep['contact_frame'] / rep['fps']:.2f} 秒）")
    st.caption(f"技术标准：{rep['stroke_name']} {rep['standard_version']}（{rep['standard_status']}）")

    if rep["phase_scores"]:
        names = {"backswing": "引拍", "acceleration": "挥拍加速", "contact": "击球", "follow_through": "随挥",
                 "effect": "击球效果"}
        st.bar_chart(pd.DataFrame({"得分": {names.get(k, k): v for k, v in rep["phase_scores"].items()}}))

    st.subheader("主要问题与练习建议")
    if not rep["issues"]:
        st.success("各项可测指标均在合理区间内。")
    for it in rep["issues"][:3]:
        when = "" if it["evidence_frame"] is None else f" · 第 {it['evidence_frame']} 帧"
        with st.container(border=True):
            st.markdown(f"**{it['phase_name']}：{it['name']}**{when}")
            st.write(f"测量值 {it['value']}{it['unit']}，合理区间 {it['range'][0]:g}～{it['range'][1]:g}{it['unit']}")
            if it["cause"]:
                st.write("原因：" + it["cause"])
            if it["drill"]:
                st.write("练习：" + it["drill"])

    st.subheader("“理想自我”示范")
    ideal, cors = make_ideal(an)
    if cors:
        hl = {j for c in cors for j in c.joints}
        p = render_comparison(an.seq, ideal, OUT / f"ideal_{tag}.mp4", an.phases, hl)
        st.video(str(p))
        after = analyze(ideal, an.standard, Context(landing_depth=None), phases=an.phases).to_dict()
        st.caption(f"橙色为修正后的肢体。修正项：{'、'.join(c.name for c in cors)}。"
                   f"按相同节奏重新评估，动作部分得分约为 {after['total']}。{UNSUPPORTED_NOTE}")
    else:
        st.info("本次没有需要做骨架修正的问题。" + UNSUPPORTED_NOTE)

    if video_path and raw_seq is not None:
        st.subheader("原视频骨架叠加")
        ev = {i["evidence_frame"]: i["name"] for i in rep["issues"][:3] if i["evidence_frame"] is not None}
        ph = replace(an.phases, **{k: v + offset for k, v in an.phases.to_dict().items()})
        st.video(str(render_overlay(video_path, raw_seq, OUT / f"overlay_{tag}.mp4", ph, ev)))

    with st.expander("全部指标明细"):
        st.dataframe(pd.DataFrame([{k: i[k] for k in ("phase_name", "name", "value", "unit", "range", "score",
                                                         "status", "evidence_frame", "note")}
                                   for i in rep["indicators"]]), width="stretch")
    with st.expander("文字报告"):
        st.text(render_text(rep))
    st.download_button("下载报告 JSON", json.dumps(rep, ensure_ascii=False, indent=2), "report.json")
    return rep


def page_diagnose():
    st.header("动作诊断")
    st.write("上传一次击球的慢动作视频（建议 120 帧/秒以上，侧面固定机位，全身入画，每段只含一次击球）。"
             "也可以先用合成示例体验流程。")
    tab_video, tab_demo = st.tabs(["上传视频", "合成示例"])
    with tab_video:
        c1, c2, c3 = st.columns(3)
        stroke = c1.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get)
        hand = c2.radio("持拍手", ["right", "left"], format_func={"right": "右手", "left": "左手"}.get, horizontal=True)
        depth = c3.number_input("落点深度（可选，离网距离/半场长）", 0.0, 1.2, value=None, step=0.05)
        cap = st.number_input("拍摄帧率（可选）：慢动作视频被导出成 30 帧/秒时填写真实拍摄帧率，如 240；"
                              "不填则自动判断", 0, 1000, value=None, step=30)
        side = st.file_uploader("侧面机位视频", type=["mp4", "mov", "avi", "m4v"])
        back = st.file_uploader("身后机位视频（可选）", type=["mp4", "mov", "avi", "m4v"])
        sid = st.text_input("学号（可选，填写后存入个人档案）")
        if side and st.button("开始分析", type="primary"):
            from peskill.perception.pose_mediapipe import extract_pose
            with st.spinner("正在识别人体关键点并分析……首次运行需下载模型，请稍候"):
                tmp = Path(tempfile.mkdtemp())
                sp = tmp / ("side" + Path(side.name).suffix)
                sp.write_bytes(side.getbuffer())
                model = pose_model()
                raw = extract_pose(sp, model, "side", hand, max_frames=int(MAX_SECONDS * 240), capture_fps=cap or None)
                bseq = None
                if back:
                    bp = tmp / ("back" + Path(back.name).suffix)
                    bp.write_bytes(back.getbuffer())
                    bseq = extract_pose(bp, model, "back", hand, max_frames=int(MAX_SECONDS * 240),
                                        capture_fps=cap or None)
                if np.isnan(raw.image[..., 0]).mean() > 0.5:
                    st.error("超过一半的帧没有识别到人体，请检查拍摄角度、光线和是否全身入画。")
                    return
                try:
                    clip = analyze_clip(raw, stroke, Context(landing_depth=depth), back=bseq, fps_given=bool(cap))
                except NoStrokeError as e:
                    st.error(str(e))
                    return
            raw = replace(raw, handedness=clip.handedness)
            rep = show_analysis(clip.main_analysis, str(sp), raw, tag="upload", clip=clip)
            if sid:
                db = get_archive()
                db.upsert_student(sid, class_name="自主上传")
                db.add_session(sid, rep)
                st.success(f"已存入 {sid} 的技能档案。")
    with tab_demo:
        flaws = st.multiselect("注入技术缺陷", list(FLAWS) + ["chain_wrong"],
                               format_func=lambda k: FLAWS.get(k, "发力顺序不对"), default=["elbow_low"])
        fps = st.select_slider("拍摄帧率", [30, 60, 120, 240], value=120)
        if st.button("生成并分析"):
            seq, d = generate(SynthConfig(fps=fps, flaws=tuple(flaws)))
            show_analysis(analyze(seq, "forehand_clear", Context(landing_depth=d)), tag="demo")
            st.caption("合成示例仅用于演示流程。把帧率调到 30，可以看到低帧率会让击球瞬间的判断变差。")


def page_profile():
    st.header("个人成长档案")
    db = get_archive()
    students = db.students()
    if not students:
        st.info("还没有学生记录。")
        return
    sid = st.selectbox("学生", [s["id"] for s in students],
                       format_func=lambda x: next(f"{s['id']} {s['name'] or ''}（{s['class_name']}）"
                                                  for s in students if s["id"] == x))
    stroke = st.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get, key="pf_stroke")
    prof = student_profile(db, sid, stroke)
    if not prof["growth"]:
        st.info("该学生还没有这个动作的测评记录。")
        return
    g = pd.DataFrame(prof["growth"]).set_index("day")
    st.subheader("成长曲线")
    st.line_chart(g[["total"]].rename(columns={"total": "总分"}))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("各技能点掌握概率")
        st.bar_chart(pd.DataFrame({"掌握概率": prof["mastery"]}))
    with c2:
        st.subheader("下一步优先练习")
        for r in prof["recommendations"]:
            with st.container(border=True):
                st.markdown(f"**{r['skill']}**（优先级 {r['priority']}）")
                st.write(r["drill"])
    st.caption("掌握概率由运动技能追踪模型根据历次测评动态估计，并考虑了间隔时间带来的遗忘。")


def page_teacher():
    st.header("教师端：班级总览")
    db = get_archive()
    classes = db.classes()
    if not classes:
        st.info("暂无班级数据。")
        return
    cls = st.selectbox("班级", classes)
    stroke = st.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get, key="t_stroke")
    rows = []
    for s in db.students(cls):
        ss = db.sessions(s["id"], stroke)
        if ss:
            rows.append({"学号": s["id"], "姓名": s["name"], "测评次数": len(ss), "首次": ss[0]["total"],
                         "最近": ss[-1]["total"], "进步": round((ss[-1]["total"] or 0) - (ss[0]["total"] or 0), 1),
                         "最近记录编号": ss[-1]["id"], "教师复核分": ss[-1]["reviewed_total"]})
    if not rows:
        st.info("该班级没有这个动作的测评记录。")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
    std = load_standard(stroke)
    names = {i.id: i.name for i in std.indicators}
    err = db.class_errors(cls, stroke)
    if err:
        st.subheader("班级高频问题（“需改进”次数）")
        st.bar_chart(pd.DataFrame({"次数": {names.get(r["indicator"], r["indicator"]): r["n"] for r in err}}))
    st.subheader("复核评分")
    with st.form("review"):
        session_id = st.selectbox("测评记录编号", df["最近记录编号"].tolist())
        new_total = st.number_input("复核后总分", 0.0, 100.0, 80.0)
        comment = st.text_input("评语")
        if st.form_submit_button("提交复核"):
            db.add_review(int(session_id), "教师", new_total, comment)
            st.success("已保存。复核结果会用于后续校准评分权重。")


def page_validity():
    st.header("评分可信度检验")
    st.write("流程：多名教师独立打分 → 计算教师间一致性（ICC）→ 按学生分组做交叉验证，"
             "检验系统评分与教师平均分的相关性。下方用合成数据演示，也可以上传真实数据。")
    up = st.file_uploader("上传 CSV（列：group、expert、s_<指标>；可选 rater_1、rater_2…）", type=["csv"])
    from peskill.analysis.calibration import fit_weights, group_cv, icc
    std = load_standard("forehand_clear")
    ids = [i.id for i in std.indicators]
    w0 = np.array([i.weight for i in std.indicators])
    if up is not None:
        df = pd.read_csv(up)
        S = df[[f"s_{i}" for i in ids]].to_numpy(float)
        y, groups = df["expert"].to_numpy(float), df["group"].to_numpy()
        rater_cols = [c for c in df.columns if c.startswith("rater_")]
        ratings = df[rater_cols].to_numpy(float) if len(rater_cols) >= 2 else None
    elif st.button("用合成数据演示"):
        from peskill.data.demo import simulate_expert_ratings
        with st.spinner("生成中……"):
            S, ratings, groups, _, _ = simulate_expert_ratings()
        y = ratings.mean(axis=1)
    else:
        return
    if ratings is not None:
        st.subheader("教师间一致性")
        st.json(icc(ratings))
    st.subheader("系统评分与教师评分（按学生分组交叉验证）")
    st.json(group_cv(S, y, groups, ids, w0))
    cal = fit_weights(S, y, ids, w0)
    names = {i.id: i.name for i in std.indicators}
    st.subheader("校准后的指标权重")
    st.bar_chart(pd.DataFrame({"权重": {names[k]: v for k, v in cal.as_dict().items()}}))


def page_standards():
    st.header("技术标准库")
    stroke = st.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get, key="std")
    std = load_standard(stroke)
    st.caption(f"版本 {std.version} · {std.status}")
    st.dataframe(pd.DataFrame([{"阶段": i.phase, "指标": i.name, "合理区间": f"{i.range[0]:g}～{i.range[1]:g}",
                                "单位": i.unit, "权重": i.weight, "依赖": "、".join(i.requires) or "—",
                                "错误": "；".join(e["name"] for e in i.errors.values())}
                               for i in std.indicators]), width="stretch", hide_index=True)
    st.write("新增运动项目时，按相同格式编写 peskill/standards/<项目>.yaml 即可接入评分流程。")


PAGES = {"动作诊断": page_diagnose, "个人成长档案": page_profile, "教师端": page_teacher,
         "评分可信度": page_validity, "技术标准库": page_standards}

st.sidebar.title("体育技术动作智能评价系统")
st.sidebar.caption("高校体育动作技能 · 羽毛球示范版 v0.1")
choice = st.sidebar.radio("功能", list(PAGES))
st.sidebar.info("当前技术标准为初稿，阈值待指导教师审定；演示班级为合成数据。")
PAGES[choice]()
