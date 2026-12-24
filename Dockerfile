# syntax=docker/dockerfile:1
# ^ required: the index-fetch step below uses a heredoc, which needs the
#   BuildKit Dockerfile frontend 1.4 or newer.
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
COPY requirements-serve.txt /tmp/requirements-serve.txt
RUN pip install --no-cache-dir -r /tmp/requirements-serve.txt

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

# The FAISS index is tracked in git-LFS. A build host that clones without
# fetching LFS objects gets ~130-byte pointer files instead of 85 MB of index,
# and the app would fail at startup with an unhelpful deserialisation error.
#
# So: detect a pointer and fetch the real file instead. The source is this
# repository's own LFS storage. Note that raw.githubusercontent.com serves the
# POINTER for an LFS-tracked file; media.githubusercontent.com/media/... is the
# path that serves the real bytes.
#
# Cost: ~85 MB per build against GitHub's 1 GB/month LFS bandwidth, so roughly
# a dozen builds a month. At the expected handful of deploys that is
# comfortable, but a host that rebuilds on every push can exhaust it, and the
# failure then looks like a broken build rather than a spent quota.
#
# Uses urllib rather than curl so nothing extra is installed.
ARG INDEX_URL=https://media.githubusercontent.com/media/AkshatJ24/MedQA-RAG/main/src/data/faiss_index
RUN python - "$INDEX_URL" <<'PY'
import os, sys, urllib.request
base = sys.argv[1].rstrip("/")
d = "/app/src/data/faiss_index"
for name, least in (("index.faiss", 50_000_000), ("index.pkl", 20_000_000)):
    path = os.path.join(d, name)
    size = os.path.getsize(path) if os.path.exists(path) else 0
    with open(path, "rb") as f:
        head = f.read(42)
    if size > least and not head.startswith(b"version https://git-lfs"):
        print(f"{name}: {size/1e6:.1f} MB already present", flush=True)
        continue
    print(f"{name}: {size} bytes is a git-LFS pointer - downloading", flush=True)
    urllib.request.urlretrieve(f"{base}/{name}", path)
    got = os.path.getsize(path)
    if got < least:
        raise SystemExit(f"{name}: downloaded only {got} bytes, expected >= {least}")
    print(f"{name}: fetched {got/1e6:.1f} MB", flush=True)
PY

WORKDIR /app/src

# 7860 is the port Hugging Face routes to by default. Render and similar hosts
# inject their own $PORT instead, so the value is read at runtime with 7860 as
# the fallback; EXPOSE is only documentation and does not bind anything.
ENV PORT=7860
EXPOSE 7860

# Measured cold start is 2.3 s from `docker run` to a healthy /api/health
# (mean of three runs), because the ONNX session initialises far faster than
# the PyTorch model it replaced and the encoder is baked into the image. 30 s
# leaves more than a tenfold margin; /api/health reports "loading" rather than
# failing while the index is still being read, so an early probe is harmless.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "\
import os,urllib.request,sys; \
p=os.environ.get('PORT','7860'); \
sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/api/health',timeout=5).status==200 else 1)"

# One worker on purpose: the FAISS index and the embedding model are held in
# memory per process, so a second worker would double a ~700 MB footprint. It
# is also what makes the in-process rate limiter correct — see ratelimit.py.
# Shell form on purpose, so $PORT is expanded at run time rather than baked in
# at build time. `exec` keeps uvicorn as PID 1 so it receives SIGTERM directly
# and shuts down cleanly instead of being killed after a timeout.
CMD ["sh", "-c", "exec python -m uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
