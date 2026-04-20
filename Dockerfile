# ── 阶段 1：依赖构建层（build stage）──────────────────
# 使用 slim 基础镜像，减少最终体积
FROM python:3.11-slim AS builder

# 设置工作目录
WORKDIR /app

# 先只复制依赖文件，充分利用 Docker 层缓存
# 只有 requirements.txt 变化时才重新安装依赖
COPY requirements.txt .

# 安装依赖到独立目录，方便多阶段复制
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── 阶段 2：最终运行层（runtime stage）────────────────
FROM python:3.11-slim AS runtime

# 安全最佳实践：创建非 root 用户运行应用
RUN useradd --create-home --shell /bin/bash trader

WORKDIR /app

# 从 builder 层复制已安装的依赖
COPY --from=builder /install /usr/local

# 复制策略源码（.dockerignore 会自动排除 .env 等敏感文件）
COPY --chown=trader:trader swing_pcr_iv_rsi_strategy.py .

# 切换到非 root 用户
USER trader

# 环境变量声明（实际值通过 docker run -e 或 .env 文件注入，绝不 hardcode）
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENAI_API_KEY="" \
    ALPACA_API_KEY="" \
    ALPACA_SECRET_KEY="" \
    ALPACA_BASE_URL="https://paper-api.alpaca.markets"

# 运行策略（回测模式）
CMD ["python", "swing_pcr_iv_rsi_strategy.py"]