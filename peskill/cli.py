"""命令行入口：peskill <子命令>。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_seq(path: str, view: str, hand: str, model: str):
    from peskill.core.pose import PoseSequence
    if path.endswith(".npz"):
        seq = PoseSequence.load(path)
        seq.view, seq.handedness = view, hand
        return seq
    from peskill.models import ensure_pose_model
    from peskill.perception.pose_mediapipe import extract_pose
    model_path = model if Path(model).exists() else ensure_pose_model(model)
    return extract_pose(path, model_path, view=view, handedness=hand)


def cmd_extract(a):
    seq = _load_seq(a.video, a.view, a.hand, a.model)
    seq.save(a.output)
    print(f"已保存 {seq.n_frames} 帧关键点到 {a.output}")


def cmd_analyze(a):
    from peskill.feedback.report import render_text
    from peskill.service import AnalysisRequest, run

    out = Path(a.out)
    req = AnalysisRequest(side=a.side, back=a.back, stroke=a.stroke, handedness=a.hand,
                          landing_depth=a.landing_depth, capture_fps=a.capture_fps, pose_model=a.model)
    from peskill.pipeline import NoStrokeError
    try:
        res = run(req, out, progress=lambda f, m: print(f"[{f:4.0%}] {m}", flush=True))
    except NoStrokeError as e:
        raise SystemExit(f"无法分析：{e}")
    print(render_text(res.report))
    if a.student:
        from peskill.storage.db import Archive
        db = Archive(a.db)
        db.upsert_student(a.student)
        sid = db.add_session(a.student, res.report, a.day, str(out))
        print(f"已存入档案：学生 {a.student}，记录 {sid}")
    print(f"输出目录：{out}")


def cmd_build_standard(a):
    from peskill.analysis.standard_builder import format_check, format_ranges, run_build
    res = run_build(a.expert, a.stroke, a.out, a.novice, a.hand, a.capture_fps, a.model, a.min_n)
    print(format_ranges(res["ranges"]))
    print(format_check(res["check"]))
    print(f"\n新标准：{res['standard']}")
    if res.get("template"):
        print(f"标准动作模板：{res['template']}")
    print("请指导教师审定后，再复制到 peskill/standards/ 替换原文件。")


def cmd_serve(a):
    import uvicorn
    uvicorn.run("peskill.api.app:app", host=a.host, port=a.port, workers=1, reload=False)


def cmd_profile(a):
    from peskill.storage.db import Archive
    from peskill.tracking.profile import student_profile
    print(json.dumps(student_profile(Archive(a.db), a.student, a.stroke), ensure_ascii=False, indent=2))


def cmd_demo(a):
    from peskill.data.demo import populate_demo
    from peskill.storage.db import Archive
    populate_demo(Archive(a.db), a.students, a.weeks)
    print(f"已生成演示班级数据：{a.db}")


def cmd_calibrate(a):
    """输入 CSV：每行一段视频，含 group（学生编号）、expert（教师平均分）以及 s_<指标> 列。"""
    import pandas as pd

    from peskill.analysis.calibration import fit_weights, group_cv
    from peskill.analysis.standards import load_standard
    std = load_standard(a.stroke)
    df = pd.read_csv(a.csv)
    ids = [i.id for i in std.indicators]
    S = df[[f"s_{i}" for i in ids]].to_numpy(float)
    w0 = np.array([i.weight for i in std.indicators])
    cv = group_cv(S, df["expert"].to_numpy(float), df["group"].to_numpy(), ids, w0, a.lam)
    cal = fit_weights(S, df["expert"].to_numpy(float), ids, w0, a.lam)
    print(json.dumps({"cross_validation": cv, "weights": cal.as_dict()}, ensure_ascii=False, indent=2))


def cmd_icc(a):
    import pandas as pd

    from peskill.analysis.calibration import icc
    df = pd.read_csv(a.csv)
    print(json.dumps(icc(df[a.columns.split(",")].to_numpy(float)), ensure_ascii=False, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="peskill", description="基于视觉姿态比对的体育技术动作智能评价系统")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("extract", help="从视频提取关键点（.npz）")
    s.add_argument("video"); s.add_argument("-o", "--output", default="pose.npz")
    s.add_argument("--view", default="side", choices=["side", "back"])
    s.add_argument("--hand", default="right", choices=["right", "left"])
    s.add_argument("--model", default="full", help="lite/full/heavy 或 .task 文件路径")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("analyze", help="分析一次击球，输出报告与理想自我示范")
    s.add_argument("side", help="侧面机位视频或 .npz")
    s.add_argument("--back", help="身后机位视频或 .npz（可选）")
    s.add_argument("--stroke", default="forehand_clear")
    s.add_argument("--hand", default="right", choices=["right", "left"])
    s.add_argument("--landing-depth", type=float, default=None, help="落点深度（离网距离/半场长）")
    s.add_argument("--capture-fps", type=float, default=None, help="慢动作视频的真实拍摄帧率，如 240")
    s.add_argument("--model", default="full")
    s.add_argument("--out", default="out")
    s.add_argument("--student"); s.add_argument("--day"); s.add_argument("--db", default="data/peskill.db")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("profile", help="查看学生技能档案、掌握度与练习推荐")
    s.add_argument("student"); s.add_argument("--stroke", default="forehand_clear")
    s.add_argument("--db", default="data/peskill.db"); s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("demo", help="生成演示用的班级合成数据")
    s.add_argument("--db", default="data/demo.db"); s.add_argument("--students", type=int, default=12)
    s.add_argument("--weeks", type=int, default=8); s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("calibrate", help="用专家评分校准权重并做按学生分组的交叉验证")
    s.add_argument("csv"); s.add_argument("--stroke", default="forehand_clear")
    s.add_argument("--lam", type=float, default=1.0); s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("icc", help="计算教师评分一致性 ICC")
    s.add_argument("csv"); s.add_argument("--columns", required=True, help="评分列名，逗号分隔")
    s.set_defaults(fn=cmd_icc)

    s = sub.add_parser("build-standard", help="用标准动作数据生成合理区间和标准动作模板（可选初学者数据算区分度）")
    s.add_argument("expert", nargs="+", help="标准动作视频/.npz 文件或目录")
    s.add_argument("--novice", nargs="*", help="初学者视频/.npz 文件或目录（用于计算区分度）")
    s.add_argument("--stroke", default="forehand_clear")
    s.add_argument("--hand", default="right", choices=["right", "left"])
    s.add_argument("--capture-fps", type=float, default=None)
    s.add_argument("--model", default="full")
    s.add_argument("--min-n", type=int, default=8, help="每个指标至少需要多少次击球才更新区间")
    s.add_argument("--out", default="out/standards")
    s.set_defaults(fn=cmd_build_standard)

    s = sub.add_parser("serve", help="启动后端 API 服务（接口文档在 /docs）")
    s.add_argument("--host", default="0.0.0.0"); s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
