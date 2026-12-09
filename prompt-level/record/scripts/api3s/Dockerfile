# Step 3s: the selection loop against a hosted model, in a Linux container so the sandbox's
# Linux limits apply to model-written code. Source is mounted read-only at /work/src.
FROM python:3.10-slim
RUN pip install --no-cache-dir "numpy<2.3" omegaconf pydantic pyyaml pytest
WORKDIR /work
ENV PYTHONPATH=/work/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
