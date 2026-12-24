<div align="center">

# MedQA

**A medical FAQ assistant that refuses to answer when it lacks the evidence.**

A retrieval-augmented generation system over the NIH MedQuAD corpus: structure-aware chunking, a three-state similarity gate that decides *before* the model is called, history-aware follow-ups, source attribution on every answer, a FastAPI service with SSE streaming, and a RAGAS evaluation dashboard served from stored runs.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-40%2C623%20chunks-2F3FE8)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-MiniLM--L6--v2-005CED?logo=onnx&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-gpt--oss--20b-F55036)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C)

**[Live demo](https://medqa-rag.onrender.com/)** · [Streamlit version](https://huggingface.co/spaces/iamAkshat/MedQA-RAG-assistant) · [How it works](#how-it-works) · [Results](#results) · [Limitations](#design-decisions-and-limitations)

<sub>The live demo is the FastAPI interface shown below, running as a container on a free tier that sleeps after 15 minutes idle — the first visit wakes it. A Hugging Face Space still serves the original Streamlit UI from the same pipeline in <code>src/chain.py</code>. The demo is limited to 40 questions a day in total, because the Groq free tier allows 100 calls and each question costs two.</sub>

![MedQA answering a question with its retrieved NIH records](docs/screenshots/answer-with-sources.jpg)

</div>

---

## Why this project

Most RAG demos retrieve some documents, generate an answer, and stop. In medicine a confidently wrong answer is the failure mode that matters, so MedQA is built around the opposite instinct: **decide whether there is evidence before calling the model at all.**

- **The gate runs before generation.** A query that falls below the similarity threshold returns a fixed refusal and never reaches the LLM — so a refusal costs one API call instead of two, and no amount of prompt-following can make the model improvise.
- **Three states, not two.** "Medical, but I lack the evidence" and "not a medical question" are different failures and get different responses.
- **The gate judges what the model will actually see.** Retrieval and gating are one search, and the document the verdict rests on is pinned into the result, so the gate can never approve evidence the model does not receive.
- **Every answer carries its sources.** The retrieved NIH records are returned with the answer, with per-stage timings.
- **Measured against a baseline.** RAGAS faithfulness, A/B against the same model with no retrieval.
- **The limitations are written down.** The most serious one was found by hand, not by the benchmark, and the benchmark still cannot see it. It is documented below rather than omitted.

## Results

Evaluated with RAGAS on **50 MedQuAD questions**, against the same model answering with no retrieval.

| Metric | MedQA RAG | Zero-shot baseline |
|---|---|---|
| **Faithfulness** | **0.4937** | 0.3916 |
| Delta | **+0.1021 (+26.1%)** | — |

Faithfulness asks whether every claim in the answer is supported by the retrieved context — a direct measure of hallucination.

**Refusal accounting** on the same run — 38.0% of questions were not answered:

| Outcome | Count | Meaning |
|---|---|---|
| Stopped by the similarity gate | 2 | Below `SIMILARITY_THRESHOLD`; never reached the model |
| Declined by the model | 17 | Retrieved context existed but did not support an answer |
| Answered | 31 | |

Separating these two matters: the first is the gate working, the second is the grounding prompt working. A single "refusal rate" would hide which.

**Measured latency**, warm, from the timing breakdown the UI returns:

| Stage | Answered query | Refused query |
|---|---|---|
| Rewrite | 1.03 s | 0.30 s |
| Search + gate | 0.01 s | 0.01 s |
| Generate | 0.36 s | — |
| **Total** | **1.40 s** | **0.31 s** |

> **An honest caveat about the benchmark.** All 50 questions are *verbatim* MedQuAD questions. That makes retrieval unrealistically easy, and it means this number cannot detect how the system handles the short, natural queries real users type. See [Design decisions and limitations](#design-decisions-and-limitations).

## Screenshots

| Grounded answer with sources | Refusal, before the model is called |
|---|---|
| ![Answer with five cited NIH records](docs/screenshots/answer-with-sources.jpg) | ![Insufficient evidence refusal](docs/screenshots/refusal.jpg) |

The refusal screenshot is worth reading closely: the timings show `rewrite 0.30s · search 0.01s · total 0.31s`. There is no generate stage, because the gate stopped the request.

<details>
<summary><b>Dark mode</b> — both gate states in one conversation</summary>

![Dark mode showing an insufficient-evidence refusal above a grounded answer](docs/screenshots/dark-mode.jpg)

</details>

<details>
<summary><b>Evaluation dashboard</b> — faithfulness vs. baseline, refusal accounting, per-question results</summary>

![Evaluation dashboard](docs/screenshots/evaluation.jpg)

Served from stored runs in `src/data/eval_results/`, so the dashboard needs no API key and costs no quota to browse.

</details>

## How it works

```
User query
    │
    ▼  ① Rewrite  (one LLM call)
       Fixes medical typos: "symtoms of asthama" → "symptoms of asthma"
       Resolves follow-ups against the conversation:
         "How is it treated?" → "How is glaucoma treated?"
    │
    ▼  ② Search + gate  (one FAISS call, ~0.006s)
       Searches 20 candidates, re-ranks, keeps the top 5.
       The TOP score decides the verdict:
         cos ≥ 0.68  → reliable       → answer
         0.35–0.67   → insufficient   → "consult a professional"
         cos < 0.35  → out of domain  → "I only handle medical questions"
    │
    ▼  ③ Generate
       Top-5 chunks → gpt-oss-20b via Groq, under a strict prompt:
       answer ONLY from this context.
    │
    ▼  ④ Attribute
       Every answer returns its NIH MedQuAD sources.
```

### 1. Ingestion and chunking (`src/ingestion.py`)

MedQuAD's ~16,400 Q&A pairs become **40,623 chunks**. Chunking is structure-aware rather than uniform: `treatment`, `prevention` and `exams and tests` answers are kept whole (`NO_SPLIT_QTYPES`), because splitting a treatment protocol across chunks breaks its clinical meaning. Everything else is split at `CHUNK_SIZE = 700` with `CHUNK_OVERLAP = 100`. Chunks shorter than 60 or longer than 1,500 characters are discarded.

### 2. Embeddings

`all-MiniLM-L6-v2`, 384-dimensional and normalized, run on **ONNX Runtime** via fastembed. Because the vectors are normalized, FAISS's squared-L2 distance converts to cosine *exactly* through `cos = 1 − d²/2` — no approximation.

### 3. The gate (`src/chain.py`)

One search serves both retrieval and gating. The pipeline pulls `CANDIDATE_POOL = 20` candidates, applies a `+0.05` cosine boost to chunks whose question type matches the one detected in the query, and keeps `TOP_K = 5`. The qtype boost is a **preference, not a filter** — a strong match is never excluded for carrying the "wrong" label.

The top score alone decides the verdict, against `SIMILARITY_THRESHOLD = 0.68` and `OUT_OF_DOMAIN_THRESHOLD = 0.35`. The document that produced the verdict is pinned into the returned set, which is what guarantees the gate and the model are reasoning about the same evidence.

### 4. Conversation

Follow-ups are resolved during the rewrite step that already runs, so multi-turn costs no extra LLM call. The server is **stateless** — the client sends the history on every request (`HISTORY_TURNS = 4`, truncated to `HISTORY_CHARS = 240` per message, since only the topic matters), so one process serves many users without per-user state.

### 5. Serving (`src/api.py`)

FastAPI loads the index once in a lifespan handler and holds it in memory. Blocking retrieval runs through `run_in_threadpool` so it does not stall the event loop. Answers are available as a single JSON response or streamed token-by-token over SSE.

### 6. Rate limiting (`src/ratelimit.py`)

Two independent limits, because they defend against different things:

- **Per-client sliding window** (10 per 5 minutes), keyed on `X-Forwarded-For` — stops one visitor monopolising the demo.
- **Global daily budget** (40 questions) — unspoofable, and the one that actually protects the Groq quota.

Groq's free tier allows 100 requests/day and each question costs two calls, so the real ceiling is about 50 questions a day across all visitors.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Readiness, indexed chunk count, current rate-limit usage |
| `POST` | `/api/ask` | Ask a question — answer, sources, timings, gate verdict |
| `POST` | `/api/ask/stream` | The same, streamed token by token (SSE) |
| `GET` | `/api/eval-runs` | List stored evaluation runs |
| `GET` | `/api/eval-runs/{timestamp}` | One run, with per-question rows |
| `GET` | `/api/eval-runs/{timestamp}/csv` | Download a run as CSV |

Interactive docs at `/docs`. A rate-limited request returns **429** with `Retry-After`; an upstream Groq 429 is surfaced as **503** with `Retry-After: 900` rather than being retried.

## Getting started

### Prerequisites

- Python 3.10+
- A free [Groq API key](https://console.groq.com) — no card required

```bash
# 1. Clone and install
git clone https://github.com/AkshatJ24/MedQA-RAG.git
cd MedQA-RAG
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env

# 2. Build the index (once, ~3 minutes)
#    Skipped if you cloned with git-LFS — the index is already in the repo.
cd src
python ingestion.py

# 3. Run the web app
python -m uvicorn api:app --port 8000
#    → http://127.0.0.1:8000/   ·   docs at /docs

# 4. Or the original Streamlit UI
streamlit run app.py

# 5. Evaluation (costs Groq quota)
python eval.py --sample-size 10   # quick
python eval.py --sample-size 50   # full
```

### Container

```bash
docker build -t medqa .
docker run --rm -p 7860:7860 --env-file .env medqa
```

The port is read from `$PORT` at run time and defaults to 7860, so the same image serves a host that injects its own port. If the FAISS index is present only as a git-LFS pointer — which happens on a build host that clones without fetching LFS objects — the build detects that and downloads the real index instead of failing at startup.

## Deployment

| Part | Platform | Notes |
|---|---|---|
| **FastAPI UI** | **Render** — [medqa-rag.onrender.com](https://medqa-rag.onrender.com/) | Docker blueprint in `render.yaml`, built from the root `Dockerfile`. Free tier: 512 MB, sleeps after 15 min idle. `GROQ_API_KEY` is `sync: false`, so it is set in the dashboard and never committed |
| Streamlit UI | **Hugging Face** — [MedQA-RAG-assistant](https://huggingface.co/spaces/iamAkshat/MedQA-RAG-assistant) | Synced from GitHub by a workflow that injects the Space front-matter rather than keeping a second README |

A GitHub Actions workflow mirrors `main` to the Space on every push, injecting the Space front-matter rather than keeping a second copy of the README. Docker and Gradio SDKs on a free Hugging Face Space require PRO, which is why the Space still runs Streamlit.

### Why ONNX instead of PyTorch

The encoder is `all-MiniLM-L6-v2` either way; only the runtime changed. PyTorch accounted for most of the image and most of its memory while only ever running one small model on CPU.

| | sentence-transformers | ONNX Runtime |
|---|---|---|
| Image size | 2.84 GB | **1.11 GB** |
| Memory, serving | 561 MiB | **360 MiB** |
| Cold start to healthy | ~40 s | **2.3 s** |
| Search (embed + FAISS) | ~0.030 s | **0.0057 s** |

The existing index did **not** need rebuilding. The two encoders agree to within 1.5e-07 per component; across a sample of real queries the top-5 documents were identical, the largest similarity difference was 1.2e-07, and no gate verdict changed — so the 0.68 threshold and the stored evaluation remain valid.

Memory under a hard 512 MB cap, which is what a free tier gives you:

| | Under a 512 MB cap |
|---|---|
| Idle after the index loads | 417 MiB |
| After serving a question | 424 MiB |
| Under 4 concurrent requests | 435 MiB |

Concurrency barely moves the number because memory is dominated by the loaded index and encoder, not by per-request state. The PyTorch build did not fit at all.

## Project structure

```
├── src/
│   ├── ingestion.py        # Dataset loading, structure-aware chunking, FAISS build
│   ├── chain.py            # RAG pipeline — rewrite, search + gate, generation
│   ├── api.py              # FastAPI backend (REST + SSE + eval endpoints)
│   ├── ratelimit.py        # Per-client window + global daily budget
│   ├── app.py              # Streamlit UI (what the Space serves)
│   ├── eval.py             # RAGAS A/B evaluation
│   ├── static/             # Web frontend — index.html, styles.css, app.js
│   └── data/
│       ├── faiss_index/    # 40,623 chunks (git-LFS)
│       └── eval_results/   # Timestamped CSV + JSON runs
├── app.py                  # Space entry point — a shim that runs src/app.py
├── Dockerfile              # Serving image; honours $PORT, recovers LFS pointers
├── render.yaml             # Render free-tier blueprint
├── requirements.txt        # Full set — build, evaluate, both UIs
├── requirements-space.txt  # Serving subset used by the image
├── .hf/                    # Space front-matter + injector
├── .github/workflows/      # GitHub → Space sync
└── docs/screenshots/
```

`requirements-space.txt` is the serving subset. Streamlit, RAGAS, `datasets` and pandas are needed to run the old UI, build the index and score the evaluation, but not to answer a question — so anything used only for building is imported inside the function that needs it, and the image leaves it out.

## Design decisions and limitations

Stated plainly, because they are the interesting part of the project.

- **The gate does not detect invented conditions, and this is the most serious known flaw.** A made-up disease asked as a natural question passes the gate and is answered *from a different, real disease's document*:

  | Query | Score | Answered from |
  |---|---|---|
  | "What are the symptoms of Kalderash syndrome ?" | 0.7822 | Kapur Toriello syndrome |
  | "What are the symptoms of hollow heart syndrome ?" | 0.7654 | Hypoplastic left heart syndrome |
  | "What are the symptoms of Wexler-Bain disease ?" | 0.7079 | Unverricht-Lundborg disease |

  Phrasing drives this. The same conditions written tersely (*"symptoms of Kalderash syndrome"*) score 0.61–0.68 and are mostly refused; written as a full question they score 0.71–0.78, because the question *form* matches the 13,034 `symptoms` documents whether or not the disease exists. `SIMILARITY_THRESHOLD = 0.68` cannot separate the classes — real conditions span 0.72–0.82 and invented ones 0.61–0.78, so the ranges overlap, and raising the threshold would refuse real questions first. A top-1 cosine is the wrong signal; the fix is a cross-encoder re-rank or an explicit check that the retrieved document's subject appears in the query. **Treat the zero-guessing guarantee as covering out-of-domain and low-similarity queries, not fabricated disease names.**
- **The gate measures relevance, not urgency.** *"Is my chest pain right now a heart attack"* scores 0.8232 and is answered as an FAQ. Nothing distinguishes "explain this condition" from "I need help now".
- **Vocabulary gaps.** The corpus says "High Blood Pressure"; *"How is hypertension treated?"* scores 0.6184 and is refused, while *"high blood pressure treatment"* scores 0.7300. The refusal screenshot above is this limitation, not a staged example.
- **The benchmark cannot measure natural queries**, since all 50 questions are verbatim corpus questions.
- **Faithfulness is the only RAGAS metric scored.** `answer_correctness` and `context_precision` are recorded as `N/A` — judging them costs considerably more quota than the free tier allows.
- **No automated test suite or CI.** Changes are verified by scripts run against a live server, not by anything that runs on every push.
- **No retry or back-off** around Groq. A 429 is surfaced as a readable 503 with `Retry-After` rather than retried, so a burst is refused rather than queued.
- **Rate limiting is per-process and in-memory.** Correct for the single-worker container, but a second worker would get its own counters and double the effective limits. The per-client key comes from `X-Forwarded-For`, which a caller controls — the global daily budget is the part that actually holds.
- **Stateless by design.** Conversation history travels with each request. That keeps the server simple and horizontally scalable, at the cost of bandwidth on long conversations.

## Roadmap

- [ ] Cross-encoder re-rank, or a subject-in-query check, to close the invented-condition gap
- [ ] A pytest suite and CI, replacing the hand-run verification scripts
- [ ] `context_precision` and `answer_correctness`, once quota allows
- [ ] Retry with back-off around the Groq client
- [ ] Retire the Streamlit UI once the FastAPI container is the deployed demo

## Dataset

**MedQuAD** — [keivalya/MedQuad-MedicalQnADataset](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset), derived from verified NIH material. ~16,400 Q&A pairs across symptoms, treatment, prevention, causes, susceptibility, exams and tests, inheritance and outlook, indexed as 40,623 chunks.

## Medical disclaimer

For **educational purposes only**. This surfaces information from the NIH MedQuAD dataset and is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional. It is not a triage tool and must not be used in an emergency.

## Author

Built by [Akshat](https://github.com/AkshatJ24) as a RAG systems project — retrieval design and tuning, responsible model behaviour in a sensitive domain, and quantitative evaluation.

## License

Released under the [MIT License](LICENSE).
