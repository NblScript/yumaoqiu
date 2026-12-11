#!/usr/bin/env bash
# 下载 MediaPipe 姿态模型（lite / full / heavy）
set -e
python -c "from peskill.models import ensure_pose_model; import sys; [print(ensure_pose_model(v)) for v in (sys.argv[1:] or ['full'])]" "$@"
