FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-noto-cjk libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# 构建时预先下载姿态模型，避免首次访问等待
RUN python -c "from peskill.models import ensure_pose_model; ensure_pose_model('full')"
ENV PORT=8501
EXPOSE 8501
CMD streamlit run streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true
