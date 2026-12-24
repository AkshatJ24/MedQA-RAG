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
    HF_HOME=/home/user/.cache/huggingface

# torch MUST come from the CPU index, and it must come first.
#
# The default PyPI wheel bundles the whole CUDA runtime: torch itself is
# 547 MB, nvidia-cublas another 405 MB, and the remaining nvidia-* packages
# push the total past 2 GB. A Space on cpu-basic hardware has no GPU, so all
# of it is dead weight that slows every build and bloats the image. The CPU
# build is a fraction of the size.
#
# Installed BEFORE requirements-space.txt so that when sentence-transformers
# asks for torch, pip already has a satisfying version and does not reach for
# the CUDA wheel.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

# Installed as root so the packages land in the system site-packages and are
# importable by any user. Copied on its own, before the source, so that editing
# application code does not invalidate this layer and force a torch reinstall.
COPY requirements-space.txt /tmp/requirements-space.txt
RUN pip install --no-cache-dir -r /tmp/requirements-space.txt

USER user
WORKDIR /app

# Bake the embedding model into the image rather than fetching it on first
# request. all-MiniLM-L6-v2 is ~90 MB; downloading it at runtime would add that
# to cold-start latency and make startup depend on the HF hub being reachable.
# Run as `user` so the cache is owned by the account that will read it.
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copied last: this is the layer that changes on every push.
# ingestion.py derives the index path from its own __file__, so the
# src/data/faiss_index layout must be preserved exactly as it is in the repo.
COPY --chown=user:user src/ /app/src/

WORKDIR /app/src

# 7860 is the port Hugging Face routes to by default. Changing it here means
# also setting app_port in the Space front-matter.
EXPOSE 7860

# The index takes ~40 s to load, during which /api/health reports "loading"
# rather than failing, so the probe is given a generous start period.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "\
import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/api/health',timeout=5).status==200 else 1)"

# One worker on purpose: the FAISS index and the embedding model are held in
# memory per process, so a second worker would double a ~700 MB footprint. It
# is also what makes the in-process rate limiter correct — see ratelimit.py.
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
