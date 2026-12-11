"""已启用的校准权重：data/weights/<stroke>.json。"""
from __future__ import annotations

import json

from peskill.api.config import Settings


def _path(s: Settings, stroke: str):
    return s.data_dir / "weights" / f"{stroke}.json"


def load(s: Settings, stroke: str) -> dict[str, float] | None:
    p = _path(s, stroke)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(s: Settings, stroke: str, weights: dict[str, float]) -> None:
    p = _path(s, stroke)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")


def clear(s: Settings, stroke: str) -> None:
    _path(s, stroke).unlink(missing_ok=True)
