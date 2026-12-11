"""技术标准库：读取 standards/*.yaml。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

STANDARDS_DIR = Path(__file__).resolve().parent.parent / "standards"


@dataclass
class Indicator:
    id: str
    name: str
    phase: str
    unit: str
    range: tuple[float, float]
    tolerance: float
    weight: float
    requires: list[str] = field(default_factory=list)
    errors: dict = field(default_factory=dict)
    metric: str | None = None

    @property
    def metric_name(self) -> str:
        return self.metric or self.id


@dataclass
class Standard:
    stroke: str
    name: str
    version: str
    status: str
    phase_weights: dict[str, float]
    indicators: list[Indicator]
    calibrated: bool = False   # True：权重来自专家评分校准，总分按指标权重直接加权（与校准模型一致）
    contact_zone: str = "any"  # overhead 过头击球 / underhand 下手击球 / any，用于击球检测

    def indicator(self, iid: str) -> Indicator:
        for ind in self.indicators:
            if ind.id == iid:
                return ind
        raise KeyError(iid)

    def with_weights(self, weights: dict[str, float]) -> "Standard":
        """返回替换了指标权重（例如校准结果）的副本。"""
        inds = []
        for ind in self.indicators:
            d = dict(ind.__dict__)
            d["weight"] = float(weights.get(ind.id, ind.weight))
            inds.append(Indicator(**d))
        return Standard(self.stroke, self.name, self.version, self.status, dict(self.phase_weights), inds,
                        calibrated=True, contact_zone=self.contact_zone)


def available_strokes() -> list[str]:
    return sorted(p.stem for p in STANDARDS_DIR.glob("*.yaml"))


def load_standard(stroke_or_path: str | Path) -> Standard:
    p = Path(stroke_or_path)
    if not p.suffix:
        p = STANDARDS_DIR / f"{stroke_or_path}.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    inds = []
    for d in data["indicators"]:
        inds.append(Indicator(
            id=d["id"], name=d["name"], phase=d["phase"], unit=d.get("unit", ""),
            range=(float(d["range"][0]), float(d["range"][1])),
            tolerance=float(d["tolerance"]), weight=float(d.get("weight", 1.0)),
            requires=list(d.get("requires", [])), errors=d.get("errors", {}), metric=d.get("metric"),
        ))
    return Standard(data["stroke"], data["name"], str(data.get("version", "")), data.get("status", ""),
                    {k: float(v) for k, v in data["phase_weights"].items()}, inds,
                    contact_zone=data.get("contact_zone", "any"))
