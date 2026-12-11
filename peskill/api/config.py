"""后端服务配置，全部可用环境变量覆盖。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("PESKILL_DATA_DIR", "data")))
    pose_model: str = field(default_factory=lambda: os.getenv("PESKILL_POSE_MODEL", "full"))
    workers: int = field(default_factory=lambda: int(os.getenv("PESKILL_WORKERS", "1")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("PESKILL_MAX_UPLOAD_MB", "200")))
    # 设置后，所有接口都需要请求头 Authorization: Bearer <token>（公网部署时建议设置）
    api_token: str | None = field(default_factory=lambda: os.getenv("PESKILL_API_TOKEN") or None)
    cors_origins: list[str] = field(default_factory=lambda: _env_list("PESKILL_CORS_ORIGINS", "*"))
    enable_demo: bool = field(default_factory=lambda: os.getenv("PESKILL_ENABLE_DEMO", "1") == "1")
    # 球拍关键点模型（YOLO-Pose 权重），配置后自动测量前臂旋内；需要 pip install 'peskill[racket]'
    racket_model: str | None = field(default_factory=lambda: os.getenv("PESKILL_RACKET_MODEL") or None)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "peskill.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def analyses_dir(self) -> Path:
        return self.data_dir / "analyses"
