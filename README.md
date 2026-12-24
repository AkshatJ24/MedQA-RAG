# 🏥 MedQA — Healthcare FAQ Assistant

[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/iamAkshat/MedQA-RAG-assistant)
[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)](https://fastapi.tiangolo.com)
[![FAISS](https://img.shields.io/badge/FAISS-40%2C623%20chunks-orange)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A **Retrieval-Augmented Generation** system for medical questions, grounded in verified NIH MedQuAD sources — built around one idea: **the system should refuse to answer when it doesn't have the evidence**, rather than guess confidently in a domain where a wrong answer causes harm.

**🚀 Live demo:** [huggingface.co/spaces/iamAkshat/MedQA-RAG-assistant](https://huggingface.co/spaces/iamAkshat/MedQA-RAG-assistant)

---

## 📸 Screenshots

**Multi-turn conversation** — the follow-up *"How is it diagnosed?"* is resolved against the conversation before retrieval, so it retrieves glaucoma diagnostics rather than nothing. Every answer carries its retrieved NIH records and a per-stage timing breakdown.

![Chat interface, light mode](docs/images/chat-light.jpg)

**Dark mode**

![Chat interface, dark mode](docs/images/chat-dark.jpg)

**Evaluation dashboard** — RAGAS faithfulness against a zero-shot baseline, with per-question results and refusal accounting, served from stored evaluation runs.

![Evaluation dashboard](docs/images/evaluation.jpg)

> **Note on what is deployed.** The screenshots show the FastAPI web interface, which currently runs locally. The live Space still serves the original Streamlit UI (`src/app.py`); migrating the Space to a Docker SDK is the next step. Both front-ends share the same RAG pipeline in `src/chain.py`.

---

## 📊 Evaluation Results

Evaluated on **50 questions** across 5 medical categories using RAGAS (LLM-as-judge):

| Metric | RAG System | Zero-shot baseline | Delta |
|---|---|---|---|
| **Faithfulness** | **0.4937** | 0.3916 | ↑ +0.1021 (+26%) |

**Faithfulness** measures whether every statement in the answer is grounded in the retrieved NIH context — it is a direct measure of hallucination. Scoring 26% above a no-retrieval baseline is evidence that the grounding works.

**An honest caveat about this benchmark.** Every one of those 50 questions is a *verbatim* MedQuAD question. That makes retrieval unrealistically easy and means the benchmark cannot detect how the system handles the short, natural queries real users type — a class of failure that was found by hand, not by this number. See [Known limitations](#️-known-limitations).

---

## 🏗️ Architecture

```
User query
    │
    ▼  ① Rewrite  (one LLM call)
       Fixes medical typos: "symtoms of asthama" → "symptoms of asthma"
       Resolves follow-ups against the conversation:
         "How is it treated?" → "How is glaucoma treated?"
    │
    ▼  ② Search + gate  (one FAISS call, ~0.03s)
       Searches a pool of 20 candidates and scores them.
       The TOP score decides the verdict:
         cos ≥ 0.68  → reliable       → answer
         0.35–0.67   → insufficient   → "consult a professional"
         cos < 0.35  → out of domain  → "I only handle medical questions"
       The detected qtype (symptoms / treatment / …) adds a +0.05
       ranking boost — a preference, never a filter.
       The document the verdict rests on is pinned into the result,
       so the gate can never approve evidence the model does not see.
    │
    ▼  ③ Generate
       Top-5 chunks → GPT-OSS 20B via Groq, under a strict prompt:
       answer ONLY from this context.
    │
    ▼  ④ Attribute
       Every answer returns its NIH MedQuAD sources.
```

Refusals short-circuit at ② and never reach the LLM, so a refused query costs one LLM call rather than two.

---

## ✨ Key Features

**Safety-first design**
- **Zero-guessing policy** — below the similarity threshold the system returns a fixed fallback instead of generating
- **Three-state gate** — distinguishes "medical, but I lack the evidence" from "not a medical question", with different responses for each
- **Gate and retrieval are one search** — the verdict is always about documents the model actually receives
- **Strict contextual grounding** — the system prompt forbids outside knowledge
- **Source attribution** — every answer cites its NIH MedQuAD records

**Retrieval**
- **qtype as a preference, not a filter** — a `+0.05` boost for the detected question type, so a strong match is never excluded for carrying the "wrong" label
- **Structure-aware chunking** — treatment and prevention answers are kept whole, since splitting them breaks clinical meaning; long answers are split with overlap
- **Normalized embeddings** — FAISS squared-L2 converts exactly to cosine via `1 − d²/2`

**Conversation**
- **History-aware follow-ups** — references are resolved before embedding, at no extra LLM call
- **Stateless server** — conversation history is supplied by the client, so one process serves many users safely

**Evaluation**
- RAGAS faithfulness, A/B against a no-retrieval baseline
- Refusal accounting that separates gate refusals from model refusals
- Results stored as timestamped CSV + JSON and browsable in the dashboard

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Orchestration | LangChain (LCEL) |
| LLM | GPT-OSS 20B (`openai/gpt-oss-20b`) via Groq |
| Embeddings | `all-MiniLM-L6-v2` via ONNX Runtime (local, 384-dim, normalized) |
| Vector store | FAISS (CPU, flat index) — 40,623 chunks |
| Web backend | FastAPI + Uvicorn, with SSE token streaming |
| Web frontend | Vanilla HTML / CSS / JS, no build step |
| Legacy UI | Streamlit (currently what the Space serves) |
| Dataset | MedQuAD — NIH medical Q&A (~16,400 rows) |
| Evaluation | RAGAS |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- A free [Groq API key](https://console.groq.com) — no card required

### Installation

```bash
git clone https://github.com/AkshatJ24/MedQA-RAG.git
cd MedQA-RAG

python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
echo "GROQ_API_KEY=your_groq_key_here" > .env
```

### Build the index (once, ~3 minutes)

```bash
cd src
python ingestion.py
```

### Run the web app (FastAPI + static frontend)

```bash
cd src
python -m uvicorn api:app --port 8000
```

Then open <http://127.0.0.1:8000/>. Interactive API docs are at `/docs`.

The index loads once at startup and is held in memory, so the first boot takes
about a minute and every query after that is fast.

### Run the Streamlit UI instead

```bash
cd src
streamlit run app.py
```

### Run the evaluation

```bash
cd src
python eval.py --sample-size 10   # quick
python eval.py --sample-size 50   # full
```

---

## 🔌 API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Readiness and indexed chunk count |
| `POST` | `/api/ask` | Ask a question, get answer + sources + timings |
| `POST` | `/api/ask/stream` | The same, streamed token by token (SSE) |
| `GET` | `/api/eval-runs` | List stored evaluation runs |
| `GET` | `/api/eval-runs/{timestamp}` | One run, with per-question rows |
| `GET` | `/api/eval-runs/{timestamp}/csv` | Download a run as CSV |

Conversation history is passed by the client on every request, so the server holds no per-user state.

---

## 📂 Project Structure

```
MedQA-RAG/
├── src/
│   ├── ingestion.py       # Dataset loading, chunking, embedding, FAISS indexing
│   ├── chain.py           # RAG pipeline — rewrite, search + gate, generation
│   ├── api.py             # FastAPI backend (REST + SSE + eval endpoints)
│   ├── app.py             # Streamlit UI (what the Space currently serves)
│   ├── eval.py            # RAGAS A/B evaluation
│   ├── static/            # Web frontend — index.html, styles.css, app.js
│   └── data/
│       ├── faiss_index/   # FAISS index (Git LFS)
│       └── eval_results/  # Timestamped CSV + JSON results
├── app.py                 # Space entry point — a shim that runs src/app.py
├── docs/images/           # README screenshots
├── .hf/                   # Hugging Face Space front-matter + injector
├── .github/workflows/     # GitHub → Space sync
├── .streamlit/            # Streamlit theme config
├── packages.txt           # apt packages for the Space (git-lfs)
├── .env                   # GROQ_API_KEY (never committed)
└── requirements.txt
```

Hugging Face looks for `app.py` in the repository root, so that file adds `src/` to the path and launches the Streamlit UI from there.

---

## 📊 Dataset

**MedQuAD** — Medical Question Answering Dataset
- Source: [keivalya/MedQuad-MedicalQnADataset](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset)
- Origin: verified NIH (National Institutes of Health) material
- Size: ~16,400 Q&A pairs → 40,623 indexed chunks
- Question types: symptoms, treatment, prevention, causes, susceptibility, exams and tests, inheritance, outlook

---

## 🐳 Container

The app ships as a container (`Dockerfile`) serving FastAPI on port 7860.

```bash
docker build -t medqa .
docker run --rm -p 7860:7860 --env-file .env medqa
```

`requirements-space.txt` is the serving subset — Streamlit, RAGAS, `datasets`
and pandas are needed to run the old UI, build the index and score the
evaluation, but not to answer a question. Anything used only for building is
imported inside the function that needs it, so the image can leave it out.

### Why ONNX instead of PyTorch

The encoder is `all-MiniLM-L6-v2` either way; only the runtime changed.
PyTorch accounted for most of the image and most of its memory while only ever
running one small model on CPU.

| | sentence-transformers | ONNX Runtime |
|---|---|---|
| Image size | 2.84 GB | **1.11 GB** |
| Memory, serving | 561 MiB | **360 MiB** |
| Cold start to healthy | ~40 s | **2.3 s** |
| Search (embed + FAISS) | ~0.030 s | **0.0057 s** |

The existing index did **not** need rebuilding. The two encoders agree to
within 1.5e-07 per component; across a sample of real queries the top-5
documents were identical, the largest similarity difference was 1.2e-07, and
no gate verdict changed — so the 0.68 threshold and the stored evaluation
remain valid.

The 360 MiB figure matters for hosting: it fits inside a 512 MB tier, which
the PyTorch build did not.

---

## ⚠️ Known Limitations

Stated plainly, because they are the interesting part of the project.

- **The gate does not detect invented conditions, and this is the most serious known flaw.** A made-up disease asked as a natural question passes the gate and is answered *from a different, real disease's document*:

  | Query | Score | Answered from |
  |---|---|---|
  | "What are the symptoms of Kalderash syndrome ?" | 0.7822 | Kapur Toriello syndrome |
  | "What are the symptoms of hollow heart syndrome ?" | 0.7654 | Hypoplastic left heart syndrome |
  | "What are the symptoms of Wexler-Bain disease ?" | 0.7079 | Unverricht-Lundborg disease |

  Phrasing drives this. The same conditions written tersely (*"symptoms of Kalderash syndrome"*) score 0.61–0.68 and are mostly refused; written as a full question they score 0.71–0.78, because the question *form* matches the 13,034 `symptoms` documents whether or not the disease exists. `SIMILARITY_THRESHOLD = 0.68` cannot separate the classes — real conditions span 0.72–0.82 and invented ones 0.61–0.78, so the ranges overlap. Raising the threshold would refuse real questions before it refused invented ones. A top-1 cosine is the wrong signal; the fix is a cross-encoder re-rank or an explicit check that the retrieved document's subject appears in the query. **Treat the zero-guessing guarantee as covering out-of-domain and low-similarity queries, not fabricated disease names.**
- **The gate measures relevance, not urgency.** *"Is my chest pain right now a heart attack"* scores 0.8232 and is answered as an FAQ. Nothing distinguishes "explain this condition" from "I need help now".
- **The benchmark cannot measure natural queries**, as described above.
- **Vocabulary gaps.** The corpus says "High Blood Pressure"; *"How is hypertension treated?"* scores 0.6184 and is refused, while *"high blood pressure treatment"* scores 0.7300.
- **No automated test suite or CI.** Changes are verified by scripts run against a live server, not by anything that runs on every push.
- **No retry/back-off** around Groq. A 429 is reported as a readable 503 with `Retry-After` rather than retried, so a burst is refused rather than queued. The free tier allows 100 requests/day and each question costs two calls, so the ceiling is roughly 50 questions a day for all visitors combined.
- **Rate limiting is per-process and in-memory.** It is correct for the single-worker container, but running more than one worker would give each its own counters and multiply the effective limits. The per-client limit is keyed on `X-Forwarded-For`, which a caller controls — the global daily budget is the part that actually protects the quota.

---

## ⚠️ Medical Disclaimer

For **educational purposes only**. This surfaces information from the NIH MedQuAD dataset and is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional. It is not a triage tool and must not be used in an emergency.

---

## 👤 Author

Built by [Akshat](https://github.com/AkshatJ24) as a RAG systems project, demonstrating retrieval design and tuning, responsible AI behaviour in a sensitive domain, and quantitative evaluation with industry-standard tooling.
