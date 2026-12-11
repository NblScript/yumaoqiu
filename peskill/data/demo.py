"""演示数据：生成一个班级一学期的合成测评记录，用于演示全周期档案、成长曲线和教师端。

注意：这是合成数据，只用于演示软件功能，不能作为任何实验结论。
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from peskill.analysis.metrics import Context
from peskill.data.synthetic import FLAWS, SynthConfig, generate
from peskill.pipeline import analyze
from peskill.storage.db import Archive


def populate_demo(archive: Archive, n_students: int = 12, n_weeks: int = 8, class_name: str = "羽毛球选项课1班",
                  seed: int = 7, start: date | None = None) -> None:
    rng = np.random.default_rng(seed)
    start = start or date.today() - timedelta(weeks=n_weeks)
    flaw_names = list(FLAWS)
    for s in range(n_students):
        sid = f"S{s + 1:03d}"
        archive.upsert_student(sid, f"学生{s + 1}", class_name)
        # 每名学生初始有 1~3 个缺陷，每周以一定概率改掉一个
        flaws = list(rng.choice(flaw_names, size=rng.integers(1, 4), replace=False))
        skill = float(rng.uniform(0.4, 0.8))
        for w in range(n_weeks):
            # 已经改掉的问题偶尔还会复发，让数据更接近真实课堂
            now = list(flaws)
            if rng.random() < 0.35:
                now.append(str(rng.choice(flaw_names)))
            seq, depth = generate(SynthConfig(fps=120, flaws=tuple(set(now)), seed=int(rng.integers(1e9)),
                                              skill=skill))
            rep = analyze(seq, "forehand_clear", Context(landing_depth=depth)).to_dict()
            archive.add_session(sid, rep, (start + timedelta(weeks=w)).isoformat())
            if flaws and rng.random() < 0.3:
                flaws.pop(int(rng.integers(len(flaws))))
            skill = min(0.9, skill + rng.uniform(0.0, 0.05))


def simulate_expert_ratings(n_clips: int = 60, n_raters: int = 3, seed: int = 3):
    """生成"指标得分 + 多名教师评分"的合成样本，用于演示校准与一致性检验流程。"""
    from peskill.analysis.standards import load_standard
    rng = np.random.default_rng(seed)
    std = load_standard("forehand_clear")
    ids = [i.id for i in std.indicators]
    S, groups, latent = [], [], []
    flaw_names = list(FLAWS)
    for c in range(n_clips):
        flaws = tuple(rng.choice(flaw_names, size=rng.integers(0, 4), replace=False))
        skill = float(rng.uniform(0.3, 1.0))
        seq, depth = generate(SynthConfig(flaws=flaws, seed=c, skill=skill))
        an = analyze(seq, std, Context(landing_depth=depth))
        S.append([r.score for r in an.card.indicators])
        groups.append(c // 3)   # 每名"学生"3 段视频
        latent.append(7 - 1.3 * len(flaws) - 2 * (1 - skill))
    latent = np.array(latent)
    ratings = np.clip(latent[:, None] + rng.normal(0, 0.6, (n_clips, n_raters)), 1, 7)
    return np.array(S, float), ratings, np.array(groups), ids, np.array([i.weight for i in std.indicators])
