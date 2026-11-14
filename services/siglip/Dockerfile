# PyTorch 2.7.1 built for CUDA 12.6 still contains kernels for Pascal (compute
# capability 6.1, e.g. GTX 1080 Ti). The CUDA 12.8 builds dropped Pascal, so do
# not "upgrade" this tag on an old card. Pin the digest once you have tested it:
#   docker inspect --format '{{index .RepoDigests 0}}' pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .

# Model weights are downloaded on first start into the /models volume.
EXPOSE 8083
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8083", "--workers", "1"]
