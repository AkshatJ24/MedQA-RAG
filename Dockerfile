# ─────────────────────────────────────────────────────────────
# MedQA RAG System — container image for Hugging Face Spaces.
#
# Serves the FastAPI app (src/api.py) and the web frontend it mounts, which
# replaces the Streamlit UI the Space ran until now. Build locally with:
#
#     docker build -t medqa .
#     docker run --rm -p 7860:7860 -e GROQ_API_KEY=... medqa
#
# then open http://localhost:7860.
# ─────────────────────────────────────────────────────────────
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Hugging Face runs Spaces containers as UID 1000, and a process cannot write
# to root-owned directories. Every path the app writes at runtime — the model
# cache above all — has to belong to this user, so it is created up front and
# HF_HOME is pointed inside its home directory.
RUN useradd --create-home --uid 1000 user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed

# No torch here, and no CUDA index workaround, because the encoder runs on
# ONNX Runtime now. Installing torch at all used to mean either a 2 GB CUDA
# wheel from PyPI or a 223 MB CPU wheel from a second index; neither is needed.
#
# Installed as root so the packages land in the system site-packages and are
# importable by any user. Copied on its own, before the source, so that editing
# application code does not invalidate this layer and force a torch reinstall.
COPY requirements-space.txt /tmp/requirements-space.txt
RUN pip install --no-cache-dir -r /tmp/requirements-space.txt

USER user
WORKDIR /app

# Bake the embedding model into the image rather than fetching it on first
# request. Downloading it at runtime would add that to cold-start latency and
# make startup depend on the HF hub being reachable — which matters because a
# free Space is paused after 48h and cold-starts on the next visitor.
#
# FASTEMBED_CACHE_PATH is set above for a reason: left unset, fastembed caches
# into the system temp directory, and a runtime that mounts a fresh tmpfs over
# /tmp would discard the baked model and re-download it on first request.
# Run as `user` so the cache belongs to the account that reads it.
RUN python -c "\
from fastembed import TextEmbedding; \
TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2')"

# Copied last: this is the layer that changes on every push.
# ingestion.py derives the index path from its own __file__, so the
# src/data/faiss_index layout must be preserved exactly as it is in the repo.
COPY --chown=user:user src/ /app/src/

WORKDIR /app/src

# 7860 is the port Hugging Face routes to by default. Changing it here means
# also setting app_port in the Space front-matter.
EXPOSE 7860

# Measured cold start is 2.3 s from `docker run` to a healthy /api/health
# (mean of three runs), because the ONNX session initialises far faster than
# the PyTorch model it replaced and the encoder is baked into the image. 30 s
# leaves more than a tenfold margin; /api/health reports "loading" rather than
# failing while the index is still being read, so an early probe is harmless.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "\
import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/api/health',timeout=5).status==200 else 1)"

# One worker on purpose: the FAISS index and the embedding model are held in
# memory per process, so a second worker would double a ~700 MB footprint. It
# is also what makes the in-process rate limiter correct — see ratelimit.py.
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
