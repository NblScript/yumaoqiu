"""从标准动作数据生成技术标准（合理区间）与 DTW 标准动作模板。

用法见 `peskill build-standard`。流程：
1. 对每段标准动作视频（或 .npz）做完整分析（自动切分多次击球），收集每次击球的各项指标测量值；
   可信度低于 0.6 的测量值不用；
2. 合理区间取标准动作测量值的 P5～P95（绝大多数标准动作都应落在区间内），区间宽度不小于原容差
   （教师设定的“有意义的差别”）；扣分容差取稳健标准差（1.4826×MAD），且不小于原容差的一半；
   样本不足 min_n 的指标保持原值；
3. 若同时提供初学者数据，计算每个指标的区分度 AUC：在新区间下，标准动作得分高于初学者得分的概率
   （0.5 = 无法区分，1 = 完全区分），供教师审定和设定权重时参考；
4. 标准动作模板：把每次击球的手臂特征轨迹（引拍起点到随挥结束）重采样到 100 点，
   用 DTW 重心平均（DBA）得到“平均标准动作”；模板距离的合理区间用留一法估计，避免自己和自己比。

生成的是新文件，不会覆盖现有标准；经指导教师审定后再替换 peskill/standards/ 下的文件。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from peskill.analysis.dtw import arm_features, dtw_distance
from peskill.analysis.metrics import METRIC_BOUNDS, NOT_LEARNED
from peskill.analysis.scoring import interval_score
from peskill.analysis.standards import STANDARDS_DIR, Standard

TEMPLATE_LENGTH = 100
MIN_CONFIDENCE = 0.6


# ---------------------------------------------------------------- 模板
def resample(x: np.ndarray, n: int = TEMPLATE_LENGTH) -> np.ndarray:
    """把 (T, D) 轨迹线性重采样到 n 个时间点。"""
    x = np.asarray(x, float)
    if len(x) == n:
        return x
    t0 = np.linspace(0, 1, len(x))
    t1 = np.linspace(0, 1, n)
    return np.column_stack([np.interp(t1, t0, x[:, d]) for d in range(x.shape[1])])


def swing_features(analysis) -> np.ndarray:
    """一次击球的手臂特征轨迹（引拍起点到随挥结束），重采样到固定长度。"""
    ph = analysis.phases
    feats = arm_features(analysis.kin)[ph.backswing_start:ph.follow_end + 1]
    return resample(np.nan_to_num(feats))


def dba(series: list[np.ndarray], n_iter: int = 5, init: np.ndarray | None = None) -> np.ndarray:
    """DTW 重心平均（DTW Barycenter Averaging）：按 DTW 对齐后逐点求平均，迭代若干次。"""
    T = np.mean(series, axis=0) if init is None else init.copy()
    for _ in range(n_iter):
        acc = np.zeros_like(T)
        cnt = np.zeros(len(T))
        for x in series:
            _, path = dtw_distance(T, x)
            for i, j in path:
                acc[i] += x[j]
                cnt[i] += 1
        T = acc / np.maximum(cnt, 1)[:, None]
    return T


def template_path(stroke: str, base: Path | None = None) -> Path:
    return (base or STANDARDS_DIR) / f"{stroke}_template.npz"


_TEMPLATE_CACHE: dict[str, np.ndarray | None] = {}


def load_template(stroke: str) -> np.ndarray | None:
    if stroke not in _TEMPLATE_CACHE:
        p = template_path(stroke)
        _TEMPLATE_CACHE[stroke] = np.load(p)["template"] if p.exists() else None
    return _TEMPLATE_CACHE[stroke]


def save_template(path: Path, template: np.ndarray, n: int, stroke: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, template=template, n=n, stroke=stroke, length=TEMPLATE_LENGTH,
                        features="arm_features v1", created=str(date.today()))


# ---------------------------------------------------------------- 收集测量值
@dataclass
class Collected:
    values: pd.DataFrame                      # 每行一次击球，每列一个指标
    features: list[np.ndarray] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)


def collect(clips: list[tuple[str, object]], standard: Standard) -> Collected:
    """clips：[(来源名称, ClipAnalysis), ...]。"""
    rows, feats = [], []
    for name, clip in clips:
        for k, an in enumerate(clip.strokes):
            row = {"source": name, "stroke_index": k + 1}
            for ind in standard.indicators:
                m = an.measurements.get(ind.metric_name)
                ok = m is not None and m.available and m.confidence >= MIN_CONFIDENCE
                row[ind.id] = float(m.value) if ok else np.nan
            rows.append(row)
            feats.append(swing_features(an))
    return Collected(pd.DataFrame(rows), feats)


# ---------------------------------------------------------------- 生成区间
def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5·P(pos = neg)。"""
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def build_ranges(expert: pd.DataFrame, standard: Standard, novice: pd.DataFrame | None = None,
                 lo_q: float = 0.05, hi_q: float = 0.95, min_n: int = 8) -> pd.DataFrame:
    """返回每个指标的新区间与统计量（不修改 standard）。"""
    out = []
    for ind in standard.indicators:
        x = expert[ind.id].dropna().to_numpy() if ind.id in expert else np.array([])
        row = {"id": ind.id, "name": ind.name, "n": len(x), "old_range": list(ind.range),
               "old_tolerance": ind.tolerance, "range": list(ind.range), "tolerance": ind.tolerance,
               "updated": False, "p10": np.nan, "p50": np.nan, "p90": np.nan, "auc": np.nan}
        if ind.metric_name in NOT_LEARNED:
            row["note"] = "区间是动作定义，不从数据学习"
        elif len(x) >= min_n:
            lo, med, hi = np.quantile(x, [lo_q, 0.5, hi_q])
            if hi - lo < ind.tolerance:                    # 区间不窄于原容差
                c = (lo + hi) / 2
                lo, hi = c - ind.tolerance / 2, c + ind.tolerance / 2
            bmin, bmax = METRIC_BOUNDS.get(ind.metric_name, (None, None))
            if bmin is not None and lo < bmin:            # 平移回物理范围内，保持宽度
                lo, hi = bmin, min(hi + (bmin - lo), bmax if bmax is not None else np.inf)
            if bmax is not None and hi > bmax:
                lo, hi = max(lo - (hi - bmax), bmin if bmin is not None else -np.inf), bmax
            mad = 1.4826 * float(np.median(np.abs(x - med)))
            tol = max(mad, 0.5 * ind.tolerance, 1e-6)
            row.update(range=[round(float(lo), 4), round(float(hi), 4)], tolerance=round(tol, 4), updated=True,
                       p10=float(lo), p50=float(med), p90=float(hi))
        if novice is not None and ind.id in novice:
            r = row["range"]
            s_exp = np.array([interval_score(v, r[0], r[1], row["tolerance"]) for v in x])
            y = novice[ind.id].dropna().to_numpy()
            s_nov = np.array([interval_score(v, r[0], r[1], row["tolerance"]) for v in y])
            row["auc"] = _auc(s_exp, s_nov)
            row["n_novice"] = len(y)
        out.append(row)
    return pd.DataFrame(out)


def score_table(values: pd.DataFrame, standard: Standard) -> np.ndarray:
    """用给定标准给每次击球的测量值打总分（不重新分析视频）。"""
    from peskill.analysis.metrics import Measurement
    from peskill.analysis.scoring import score
    totals = []
    for row in values.to_dict("records"):
        meas = {}
        for ind in standard.indicators:
            v = row.get(ind.id, np.nan)
            ok = v is not None and not (isinstance(v, float) and np.isnan(v))
            meas[ind.metric_name] = Measurement(float(v), None, True) if ok else Measurement(available=False)
        totals.append(score(standard, meas).total)
    return np.array(totals, float)


def template_distances(features: list[np.ndarray], n_iter: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """返回（全体数据的模板，留一法下每次击球到“其余数据模板”的距离）。"""
    full = dba(features, n_iter=n_iter)
    loo = []
    for i in range(len(features)):
        rest = features[:i] + features[i + 1:]
        t = dba(rest, n_iter=n_iter, init=full)
        loo.append(dtw_distance(features[i], t)[0])
    return full, np.array(loo)


def write_standard(standard_yaml: Path, ranges: pd.DataFrame, out_path: Path, n_swings: int,
                   source_note: str = "") -> dict:
    """在原 YAML 基础上写入新区间，另存为新文件。"""
    data = yaml.safe_load(Path(standard_yaml).read_text(encoding="utf-8"))
    new = copy.deepcopy(data)
    by_id = {r["id"]: r for r in ranges.to_dict("records")}
    n_updated = 0
    for ind in new["indicators"]:
        r = by_id.get(ind["id"])
        if r is None or not r["updated"]:
            continue
        n_updated += 1
        ind["range"] = [float(v) for v in r["range"]]
        ind["tolerance"] = float(r["tolerance"])
        ind["data"] = {k: (None if isinstance(r.get(k), float) and np.isnan(r[k]) else
                           round(float(r[k]), 4) if isinstance(r.get(k), (float, np.floating)) else r.get(k))
                       for k in ("n", "p10", "p50", "p90", "auc", "n_novice") if k in r}
        ind["data"]["old_range"] = [float(v) for v in r["old_range"]]
    today = date.today().isoformat()
    new["version"] = f"{data.get('version', '0')}+data-{today}"
    new["status"] = (f"{n_updated} 项指标的区间由 {n_swings} 次标准动作击球生成（P5～P95）"
                     f"{'，' + source_note if source_note else ''}，待指导教师审定")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# 由 peskill build-standard 于 {today} 生成。\n"
              f"# 每个更新过的指标下 data 字段记录样本数、分位数、区分度 AUC 和原区间，供审定参考。\n"
              f"# 审定后替换 peskill/standards/{data['stroke']}.yaml 即可启用。\n")
    out_path.write_text(header + yaml.safe_dump(new, allow_unicode=True, sort_keys=False, width=120),
                        encoding="utf-8")
    return new


# ---------------------------------------------------------------- 一键生成
def _expand(paths: list[str]) -> list[Path]:
    from peskill.service import VIDEO_SUFFIXES
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_SUFFIXES | {".npz"})
        elif p.exists():
            out.append(p)
    return out


def analyze_files(paths: list[str], standard: Standard, handedness: str = "right",
                  capture_fps: float | None = None, pose_model: str = "full", log=print) -> list[tuple[str, object]]:
    from peskill.pipeline import NoStrokeError, analyze_clip
    from peskill.service import load_sequence
    clips = []
    files = _expand(paths)
    for i, f in enumerate(files, 1):
        try:
            seq = load_sequence(f, "side", handedness, pose_model, capture_fps)
            clip = analyze_clip(seq, standard, fps_given=capture_fps is not None)
            clips.append((f.name, clip))
            log(f"  [{i}/{len(files)}] {f.name}：{len(clip.strokes)} 次击球")
        except NoStrokeError as e:
            log(f"  [{i}/{len(files)}] {f.name}：跳过（{e.item.message}）")
        except Exception as e:  # noqa: BLE001  单个文件出错不影响其余
            log(f"  [{i}/{len(files)}] {f.name}：出错（{type(e).__name__}: {e}）")
    return clips


def run_build(expert_paths: list[str], stroke: str, out_dir: str | Path, novice_paths: list[str] | None = None,
              handedness: str = "right", capture_fps: float | None = None, pose_model: str = "full",
              min_n: int = 8, with_template: bool = True, log=print) -> dict:
    from peskill.analysis.standards import load_standard
    out = Path(out_dir)
    standard = load_standard(stroke)
    log("分析标准动作数据：")
    exp = collect(analyze_files(expert_paths, standard, handedness, capture_fps, pose_model, log), standard)
    nov = None
    if novice_paths:
        log("分析初学者数据：")
        nov = collect(analyze_files(novice_paths, standard, handedness, capture_fps, pose_model, log), standard)
    n = len(exp.values)
    if n == 0:
        raise ValueError("标准动作数据中没有检测到可用的击球")

    result: dict = {"n_expert_swings": n, "n_novice_swings": 0 if nov is None else len(nov.values)}
    if with_template and n >= 3:
        log(f"生成标准动作模板（{n} 次击球，DTW 重心平均）……")
        tpl, loo = template_distances(exp.features)
        save_template(template_path(stroke, out), tpl, n, stroke)
        exp.values["template_dtw"] = loo
        if nov is not None:
            nov.values["template_dtw"] = [dtw_distance(f, tpl)[0] for f in nov.features]
        result["template"] = str(template_path(stroke, out))

    ranges = build_ranges(exp.values, standard, None if nov is None else nov.values, min_n=min_n)
    yaml_path = out / f"{stroke}.yaml"
    write_standard(STANDARDS_DIR / f"{stroke}.yaml", ranges, yaml_path, n)
    new_std = load_standard(yaml_path)
    check = {"expert_old": float(np.nanmean(score_table(exp.values, standard))),
             "expert_new": float(np.nanmean(score_table(exp.values, new_std)))}
    if nov is not None:
        check["novice_old"] = float(np.nanmean(score_table(nov.values, standard)))
        check["novice_new"] = float(np.nanmean(score_table(nov.values, new_std)))
    result["check"] = check
    exp.values.to_csv(out / f"{stroke}_expert_values.csv", index=False, encoding="utf-8-sig")
    if nov is not None:
        nov.values.to_csv(out / f"{stroke}_novice_values.csv", index=False, encoding="utf-8-sig")
    ranges.to_csv(out / f"{stroke}_ranges.csv", index=False, encoding="utf-8-sig")
    result.update(standard=str(yaml_path), ranges=ranges)
    return result


def format_check(check: dict) -> str:
    s = f"平均总分  标准动作：原标准 {check['expert_old']:.1f} → 新标准 {check['expert_new']:.1f}"
    if "novice_old" in check:
        s += f"；初学者：原标准 {check['novice_old']:.1f} → 新标准 {check['novice_new']:.1f}"
    return s


def format_ranges(ranges: pd.DataFrame) -> str:
    lines = [f"{'指标':<16}{'样本':>5}  {'原区间':<20}{'新区间':<22}{'区分度AUC':>8}"]
    for r in ranges.to_dict("records"):
        old = f"[{r['old_range'][0]:g}, {r['old_range'][1]:g}]"
        new = (f"[{r['range'][0]:.3g}, {r['range'][1]:.3g}]" if r["updated"] else
               "（动作定义，不学习）" if isinstance(r.get("note"), str) else "（样本不足，未更新）")
        auc = "" if r.get("auc") is None or np.isnan(r.get("auc", np.nan)) else f"{r['auc']:.2f}"
        lines.append(f"{r['name'][:14]:<16}{r['n']:>5}  {old:<20}{new:<22}{auc:>8}")
    return "\n".join(lines)
