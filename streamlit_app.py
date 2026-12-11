"""Web 界面（Streamlit）。本地运行：streamlit run streamlit_app.py"""
from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from peskill.analysis.metrics import Context
from peskill.analysis.standards import available_strokes, load_standard
from peskill.data.synthetic import FLAWS, SynthConfig, generate
from peskill.feedback.ideal_self import UNSUPPORTED_NOTE, make_ideal
from peskill.feedback.render import render_comparison, render_keyframe, render_overlay
from peskill.feedback.report import render_text
from peskill.pipeline import analyze
from peskill.storage.db import Archive
from peskill.tracking.profile import student_profile
from peskill.web import ui

st.set_page_config(page_title="全周期智能提升系统", page_icon="🏸", layout="wide")
ui.inject_css()

DB_PATH = Path("data/app.db")
OUT = Path("data/outputs")
OUT.mkdir(parents=True, exist_ok=True)
STROKE_NAMES = {s: load_standard(s).name for s in available_strokes()}
FLAW_NAMES = dict(FLAWS, chain_wrong="发力顺序不对")
MAX_SECONDS = 12


# ---------------------------------------------------------------- 数据与模型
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


def nz(v, nd=1):
    """空值显示为“—”。"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return round(v, nd) if isinstance(v, float) else v


# ---------------------------------------------------------------- 诊断结果
def run_analysis(key: str, an, video_path: str | None = None, raw_seq=None) -> None:
    """分析一次并把结果（含视频文件）存进会话，之后的点击不会丢失结果。"""
    rep = an.to_dict()
    ideal, cors = make_ideal(an)
    ideal_path = after = None
    if cors:
        hl = {j for c in cors for j in c.joints}
        ideal_path = str(render_comparison(an.seq, ideal, OUT / f"ideal_{key}.mp4", an.phases, hl))
        after = analyze(ideal, an.standard, Context(landing_depth=None), phases=an.phases).to_dict()["total"]
    overlay = None
    if video_path and raw_seq is not None:
        ev = {i["evidence_frame"]: i["name"] for i in rep["issues"][:3] if i["evidence_frame"] is not None}
        overlay = str(render_overlay(video_path, raw_seq, OUT / f"overlay_{key}.mp4", an.phases, ev))
    frames = []
    for it in rep["issues"][:3]:
        if it["evidence_frame"] is None:
            continue
        seq = raw_seq if raw_seq is not None else an.seq
        frames.append((it["name"], it["evidence_frame"],
                       render_keyframe(seq, it["evidence_frame"], it["id"], video_path)))
    st.session_state[key] = {"rep": rep, "ideal": ideal_path, "after": after, "fixes": [c.name for c in cors],
                             "overlay": overlay, "frames": frames}


def show_result(key: str) -> None:
    res = st.session_state.get(key)
    if not res:
        return
    rep = res["rep"]
    st.divider()
    head, side = st.columns([3, 1])
    with head:
        st.subheader(f"{rep['stroke_name']} · 诊断结果")
        st.caption(f"技术标准 {rep['standard_version']}：{rep['standard_status']}")
    side.download_button("下载报告（JSON）", json.dumps(rep, ensure_ascii=False, indent=2),
                         f"report_{date.today()}.json", width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.metric("总分", nz(rep["total"]))
    c2.metric("可测指标覆盖率", f"{rep['coverage'] * 100:.0f}%",
              help="缺少球拍关键点或落点数据时，相应指标不参与评分")
    c3.metric("发现问题", f"{len(rep['issues'])} 项")

    with st.container(border=True):
        st.markdown("**挥拍时间线**")
        st.markdown(ui.svg_img(ui.swing_timeline(rep)), unsafe_allow_html=True)
        st.html('<p class="pe-note">色块宽度为各阶段的实际时长，颜色越深得分越高；黄色三角是问题出现的位置。</p>')

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### 要改的地方")
        if not rep["issues"]:
            st.success("各项可测指标都在合理区间内，保持这个动作。")
        for i, it in enumerate(rep["issues"][:3], 1):
            with st.container(border=True):
                st.html(ui.issue_card(i, it, rep["fps"]))
    with right:
        st.markdown("### 分阶段得分")
        if rep["phase_scores"]:
            st.altair_chart(ui.phase_bar(rep), width="stretch")
        if res["frames"]:
            st.markdown("### 问题画面")
            cols = st.columns(len(res["frames"]))
            for col, (name, f, img) in zip(cols, res["frames"]):
                col.image(img, caption=f"{name}（第 {f} 帧）", width="stretch")

    st.markdown("### “理想的我”")
    if res["ideal"]:
        v, txt = st.columns([3, 2], gap="large")
        v.video(res["ideal"])
        with txt:
            st.markdown(f"左边是你的动作，右边是**保留你的身材和节奏**、只修正问题之后的你。")
            st.markdown("修正了：" + "、".join(f"**{x}**" for x in res["fixes"]) + "（黄色标出）")
            st.metric("修正后动作部分得分", nz(res["after"]), delta=None if res["after"] is None or rep["total"] is None
                      else round(res["after"] - rep["total"], 1))
            st.html(f'<p class="pe-note">{UNSUPPORTED_NOTE}</p>')
    else:
        st.info("这次没有需要修正骨架的问题。" + UNSUPPORTED_NOTE)
    if res["overlay"]:
        with st.expander("原视频叠加骨架"):
            st.video(res["overlay"])

    with st.expander("全部指标"):
        df = pd.DataFrame([{"阶段": i["phase_name"], "指标": i["name"], "测量值": str(nz(i["value"], 3)),
                            "单位": i["unit"], "合理区间": f"{i['range'][0]:g}～{i['range'][1]:g}",
                            "得分": str(nz(i["score"], 2)), "状态": i["status"], "备注": i["note"] or "—"}
                           for i in rep["indicators"]])
        st.dataframe(ui.style_status_table(df), hide_index=True, width="stretch")
    with st.expander("文字报告"):
        st.text(render_text(rep))


# ---------------------------------------------------------------- 页面
def page_home():
    ui.page_title("高校体育动作技能全周期智能提升系统",
                  "用两部手机拍一次击球，系统找出动作问题、生成“理想的我”示范，并在整个学期跟踪每个技术环节的掌握情况。"
                  "当前版本以羽毛球正手击高远球、正手发高远球为示范。")
    st.html("""
    <ol class="pe-steps">
      <li><b>拍一次击球</b><p>侧面一台、身后一台手机，用慢动作（120 帧/秒以上）拍下完整的一次击球。</p></li>
      <li><b>看诊断与示范</b><p>系统按引拍、挥拍、击球、随挥分段打分，指出出问题的那一帧，并生成修正后的“理想的我”。</p></li>
      <li><b>持续练、持续测</b><p>每次测评都记入个人档案，系统估计每个技术环节的掌握程度，告诉你下一步先练什么。</p></li>
    </ol>""")
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### 怎么拍")
        st.markdown("""
- 手机固定在三脚架上，**持拍手一侧的正侧面**放一台，**身后**放一台（可选）
- 全身和球拍完整入画，背景尽量简洁，光线充足
- 打开慢动作，**120 帧/秒以上**，240 帧/秒最好
- 每段视频只拍**一次完整击球**，前后各留半秒左右
""")
    with b:
        st.markdown("### 从哪开始")
        st.page_link(PAGES["diagnose"], label="动作诊断：上传视频或先看示例", icon="🎯")
        st.page_link(PAGES["profile"], label="我的成长档案：成长曲线与练习建议", icon="📈")
        st.page_link(PAGES["teacher"], label="班级总览：教师查看与复核", icon="👥")
        st.html('<p class="pe-note">技术标准中的阈值为初稿，待指导教师审定；“演示班级”为程序生成的数据，仅用于展示功能。</p>')


def page_diagnose():
    ui.page_title("动作诊断", "上传一次击球的慢动作视频，或者先用示例看看系统会给出什么。")
    tab_video, tab_demo = st.tabs(["上传视频", "示例体验"])
    with tab_video:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            stroke = c1.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get)
            hand = c2.radio("持拍手", ["right", "left"], format_func={"right": "右手", "left": "左手"}.get,
                            horizontal=True)
            sid = c3.text_input("学号（可选）", placeholder="填写后记入个人档案")
            u1, u2 = st.columns(2)
            side = u1.file_uploader("侧面机位视频", type=["mp4", "mov", "avi", "m4v"])
            back = u2.file_uploader("身后机位视频（可选）", type=["mp4", "mov", "avi", "m4v"])
            depth = st.number_input("落点深度（可选）", 0.0, 1.2, value=None, step=0.05,
                                    help="球落点离网距离 ÷ 半场长度，1.0 为底线。没有测量可以不填。")
            go = st.button("开始分析", type="primary", disabled=side is None)
        if go and side:
            from peskill.perception.pose_mediapipe import extract_pose
            with st.status("正在分析……", expanded=True) as status:
                st.write("准备姿态模型（首次使用需下载，约半分钟）")
                model = pose_model()
                tmp = Path(tempfile.mkdtemp())
                sp = tmp / ("side" + Path(side.name).suffix)
                sp.write_bytes(side.getbuffer())
                st.write("识别侧面视频中的人体关键点")
                raw = extract_pose(sp, model, "side", hand, max_frames=int(MAX_SECONDS * 240))
                bseq = None
                if back:
                    bp = tmp / ("back" + Path(back.name).suffix)
                    bp.write_bytes(back.getbuffer())
                    st.write("识别身后视频中的人体关键点")
                    bseq = extract_pose(bp, model, "back", hand, max_frames=int(MAX_SECONDS * 240))
                if np.isnan(raw.image[..., 0]).mean() > 0.5:
                    status.update(label="识别失败", state="error")
                    st.error("超过一半的画面没有识别到人：请确认全身入画、光线充足、机位固定后重新上传。")
                    return
                st.write("分期、计算指标、生成示范视频")
                an = analyze(raw, stroke, Context(landing_depth=depth), back=bseq)
                run_analysis("res_upload", an, str(sp), raw)
                if sid:
                    db = get_archive()
                    db.upsert_student(sid, class_name="自主上传", handedness=hand)
                    db.add_session(sid, st.session_state["res_upload"]["rep"])
                status.update(label="分析完成" + (f"，已记入 {sid} 的档案" if sid else ""), state="complete",
                              expanded=False)
        show_result("res_upload")
    with tab_demo:
        with st.container(border=True):
            flaws = st.multiselect("让示例动作带上这些问题", list(FLAW_NAMES), format_func=FLAW_NAMES.get,
                                   default=["elbow_low", "bent_elbow"])
            fps = st.select_slider("拍摄帧率（帧/秒）", [30, 60, 120, 240], value=120,
                                   help="调到 30 可以看到低帧率对击球瞬间判断的影响")
            if st.button("生成示例并分析", type="primary"):
                with st.spinner("分析中……"):
                    seq, d = generate(SynthConfig(fps=fps, flaws=tuple(flaws)))
                    run_analysis("res_demo", analyze(seq, "forehand_clear", Context(landing_depth=d)))
            st.caption("示例动作由程序生成，只用来演示流程。")
        show_result("res_demo")


def page_profile():
    ui.page_title("我的成长档案", "每次测评都会更新这里：总分变化、每个技术环节的掌握程度，以及下一步先练什么。")
    db = get_archive()
    students = db.students()
    if not students:
        st.info("还没有测评记录。到“动作诊断”上传视频并填写学号，就会在这里生成档案。")
        return
    label = {s["id"]: f"{s['id']} {s['name'] or ''} · {s['class_name']}" for s in students}
    c1, c2 = st.columns(2)
    sid = c1.selectbox("学生", list(label), format_func=label.get)
    stroke = c2.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get, key="pf_stroke")
    prof = student_profile(db, sid, stroke)
    if not prof["growth"]:
        st.info("这个动作还没有测评记录。")
        return
    g = prof["growth"]
    first, last = g[0]["total"], g[-1]["total"]
    m1, m2, m3 = st.columns(3)
    m1.metric("测评次数", len(g))
    m2.metric("最近一次", nz(last), delta=None if len(g) < 2 else round(last - g[-2]["total"], 1))
    m3.metric("较第一次", nz(round(last - first, 1)) if len(g) > 1 else "—")

    with st.container(border=True):
        st.markdown("**成长曲线**")
        df = pd.DataFrame([{"日期": pd.to_datetime(x["day"]), "系统评分": x["total"],
                            "教师复核": x["reviewed_total"]} for x in g])
        st.altair_chart(ui.growth_chart(df), width="stretch")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### 各技术环节掌握程度")
        st.altair_chart(ui.hbar({k: v for k, v in prof["mastery"].items()}, "掌握概率", [0, 1]),
                        width="stretch")
        st.html('<p class="pe-note">由技能追踪模型根据历次测评估计，两次测评间隔越久，会按遗忘规律适当下调。</p>')
    with right:
        st.markdown("### 下一步先练")
        for i, r in enumerate(prof["recommendations"], 1):
            with st.container(border=True):
                st.markdown(f"**{i}. {r['skill']}**")
                st.write(r["drill"] or "请向任课老师咨询练习方法。")


def page_teacher():
    ui.page_title("班级总览", "查看全班的测评结果和高频问题，并对系统评分进行复核。复核结果会用于校准评分模型。")
    db = get_archive()
    classes = db.classes()
    if not classes:
        st.info("暂无班级数据。")
        return
    c1, c2 = st.columns(2)
    cls = c1.selectbox("班级", classes)
    stroke = c2.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get, key="t_stroke")
    rows = []
    for s in db.students(cls):
        ss = db.sessions(s["id"], stroke)
        if ss:
            rows.append({"学号": s["id"], "姓名": s["name"] or "—", "测评次数": len(ss),
                         "首次": ss[0]["total"], "最近": ss[-1]["total"],
                         "进步": round((ss[-1]["total"] or 0) - (ss[0]["total"] or 0), 1),
                         "教师复核": "—" if ss[-1]["reviewed_total"] is None else f"{ss[-1]['reviewed_total']:.1f}",
                         "记录编号": ss[-1]["id"]})
    if not rows:
        st.info("这个班级还没有该动作的测评记录。")
        return
    df = pd.DataFrame(rows)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("学生人数", len(df))
    m2.metric("最近平均分", f"{df['最近'].mean():.1f}")
    m3.metric("平均进步", f"{df['进步'].mean():+.1f}")
    m4.metric("待复核", int((df["教师复核"] == "—").sum()))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### 学生列表")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"最近": st.column_config.ProgressColumn("最近", min_value=0, max_value=100,
                                                                         format="%.1f"),
                                    "进步": st.column_config.NumberColumn("进步", format="%+.1f")})
        st.download_button("导出成绩（CSV）", df.to_csv(index=False).encode("utf-8-sig"),
                           f"{cls}_{stroke}_{date.today()}.csv", "text/csv")
    with right:
        names = {i.id: i.name for i in load_standard(stroke).indicators}
        err = db.class_errors(cls, stroke)
        st.markdown("### 高频问题")
        if err:
            st.altair_chart(ui.hbar({names.get(r["indicator"], r["indicator"]): r["n"] for r in err[:8]},
                                    "次数", fmt="d", color=ui.CLAY), width="stretch")
            st.html('<p class="pe-note">统计全班所有测评中被判为“需改进”的次数，可作为下次课的讲解重点。</p>')
        else:
            st.success("没有被判为“需改进”的指标。")

    st.markdown("### 复核评分")
    with st.form("review", border=True):
        f1, f2 = st.columns(2)
        pick = f1.selectbox("学生（最近一次测评）", df["记录编号"].tolist(),
                            format_func=lambda x: f"{df.loc[df['记录编号'] == x, '学号'].item()} "
                                                  f"{df.loc[df['记录编号'] == x, '姓名'].item()}（系统 "
                                                  f"{df.loc[df['记录编号'] == x, '最近'].item()} 分）")
        new_total = f2.number_input("复核后总分", 0.0, 100.0, 80.0, step=0.5)
        comment = st.text_input("评语（可选）")
        if st.form_submit_button("保存复核"):
            db.add_review(int(pick), "教师", new_total, comment)
            st.success("复核已保存。")
            st.rerun()


def page_validity():
    ui.page_title("评分可信度", "检验系统评分能不能代替老师的判断：先看老师之间是否一致，再看系统和老师的平均分是否一致。")
    from peskill.analysis.calibration import fit_weights, group_cv, icc
    std = load_standard("forehand_clear")
    ids = [i.id for i in std.indicators]
    names = {i.id: i.name for i in std.indicators}
    w0 = np.array([i.weight for i in std.indicators])
    with st.container(border=True):
        up = st.file_uploader("上传评分数据（CSV）", type=["csv"],
                              help="每行一段视频。列：group（学生编号）、expert（教师平均分）、s_<指标编号>（系统单项得分），"
                                   "可选 rater_1、rater_2……（各位老师的打分）")
        demo = st.button("没有数据，先用示例数据看看")
    if up is not None:
        df = pd.read_csv(up)
        S = df[[f"s_{i}" for i in ids]].to_numpy(float)
        y, groups = df["expert"].to_numpy(float), df["group"].to_numpy()
        rc = [c for c in df.columns if c.startswith("rater_")]
        ratings = df[rc].to_numpy(float) if len(rc) >= 2 else None
        st.session_state["valid"] = (S, y, groups, ratings, False)
    elif demo:
        from peskill.data.demo import simulate_expert_ratings
        with st.spinner("生成示例数据……"):
            S, ratings, groups, _, _ = simulate_expert_ratings()
        st.session_state["valid"] = (S, ratings.mean(axis=1), groups, ratings, True)
    if "valid" not in st.session_state:
        return
    S, y, groups, ratings, is_demo = st.session_state["valid"]
    if is_demo:
        st.warning("以下为程序生成的示例数据，只用于演示检验流程，不能作为结论。")
    cv = group_cv(S, y, groups, ids, w0)
    m = st.columns(4)
    if ratings is not None:
        r = icc(ratings)
        m[0].metric("教师间一致性 ICC(2,k)", f"{r['icc_2_k']:.2f}", help=f"{r['k']} 名老师，{r['n']} 段视频")
    m[1].metric("系统 vs 教师 相关系数", f"{cv['pearson_r']:.2f}", help="按学生分组交叉验证，测试学生不参与校准")
    m[2].metric("校准前相关系数", f"{cv['baseline_pearson_r']:.2f}")
    m[3].metric("平均误差（百分制）", f"{cv['mae_0_100']:.1f}")
    cal = fit_weights(S, y, ids, w0)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### 校准后的指标权重")
        st.altair_chart(ui.hbar({names[k]: v for k, v in cal.as_dict().items()}, "权重"), width="stretch")
    with right:
        st.markdown("### 怎么读这些数字")
        st.markdown("""
- **教师间一致性**：0.75 以上说明老师们的标准比较统一，可以作为系统的“标准答案”
- **相关系数**：系统评分和老师平均分的一致程度，越接近 1 越好
- **校准前后对比**：说明用老师评分校准权重带来了多少提升
- **权重**：校准后，各指标在总分中的相对重要性
""")


def page_standards():
    ui.page_title("技术标准库", "每个动作的技术标准：分哪些阶段、测哪些指标、合理区间是多少、出错时怎么练。"
                              "新增运动项目时，按同样格式写一份标准即可接入。")
    stroke = st.selectbox("动作", list(STROKE_NAMES), format_func=STROKE_NAMES.get, key="std")
    std = load_standard(stroke)
    st.caption(f"版本 {std.version}：{std.status}")
    for phase, w in std.phase_weights.items():
        inds = [i for i in std.indicators if i.phase == phase]
        if not inds:
            continue
        with st.container(border=True):
            st.markdown(f"**{ui.PHASE_LABEL.get(phase, phase)}**　阶段权重 {w:.0%}")
            st.dataframe(pd.DataFrame([{"指标": i.name, "合理区间": f"{i.range[0]:g}～{i.range[1]:g} {i.unit}",
                                        "权重": i.weight, "需要": "、".join(
                                            {"racket": "球拍关键点", "shuttle": "落点数据"}.get(r, r)
                                            for r in i.requires) or "—",
                                        "对应错误": "；".join(e["name"] for e in i.errors.values())}
                                       for i in inds]), hide_index=True, width="stretch")


PAGES = {
    "home": st.Page(page_home, title="首页", icon="🏠", url_path="home", default=True),
    "diagnose": st.Page(page_diagnose, title="动作诊断", icon="🎯", url_path="diagnose"),
    "profile": st.Page(page_profile, title="我的成长档案", icon="📈", url_path="profile"),
    "teacher": st.Page(page_teacher, title="班级总览", icon="👥", url_path="teacher"),
    "validity": st.Page(page_validity, title="评分可信度", icon="✅", url_path="validity"),
    "standards": st.Page(page_standards, title="技术标准库", icon="📋", url_path="standards"),
}
nav = st.navigation({
    "": [PAGES["home"]],
    "学生": [PAGES["diagnose"], PAGES["profile"]],
    "教师": [PAGES["teacher"], PAGES["validity"]],
    "系统": [PAGES["standards"]],
})
with st.sidebar:
    st.markdown("### 🏸 全周期智能提升系统")
    st.caption("高校体育动作技能 · 羽毛球示范版 v0.2")
nav.run()
