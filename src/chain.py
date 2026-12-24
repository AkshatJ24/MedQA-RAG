"""
chain.py — RAG Chain for Healthcare FAQ Assistant
Wires up: FAISS vectorstore → Groq LLM → LCEL chain
Features:
  - Auto qtype detection to filter retrieval
  - Similarity score threshold (zero-guessing policy)
  - Source attribution
  - Conversation memory (multi-turn)
"""

import os
import time
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from ingestion import get_vectorstore
from config import get_groq_api_key

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
# Below this score → trigger fallback.
#
# Re-tuned 0.70 → 0.68 on 2026-12-24 against a labelled set: 220 natural
# paraphrases of real MedQuAD questions (so the answering document is known
# to exist) plus 48 queries that must be refused — out-of-domain, triage,
# and 20 invented conditions.
#
#   threshold   answerable refused   out-of-domain accepted
#   0.70        14 / 220              1 / 48
#   0.68         3 / 220              1 / 48     ← chosen
#   0.66         2 / 220              1 / 48
#
# 0.68 strictly beats 0.70 here: it recovers 11 answerable questions and
# admits nothing extra.
#
# BUT THE NUMBER IS NOT THE REAL FIX, and the margin is 0.004.
# The two classes overlap. Invented conditions score ABOVE real answerable
# treatment questions, because "symptoms of X syndrome" matches the shape of
# the 13,034 symptom documents whether or not X exists:
#
#   "symptoms of Kalderash syndrome"      0.6778   invented
#   "symptoms of hollow heart syndrome"   0.6751   invented
#
# WORSE THAN THAT TABLE SUGGESTS. Those negatives were written tersely while
# the positives were natural questions, which made the negatives artificially
# easy. Asked the way a user actually types, the SAME invented conditions jump
# above every threshold considered:
#
#   "What are the symptoms of Kalderash syndrome ?"     0.7822  invented
#   "What are the symptoms of hollow heart syndrome ?"  0.7654  invented
#   "What are the symptoms of Wexler-Bain disease ?"    0.7079  invented
#
# and are answered from a DIFFERENT real disease's document (Kapur Toriello
# syndrome, Hypoplastic left heart syndrome, Unverricht-Lundborg disease).
# Real conditions span 0.72-0.82, invented ones 0.61-0.78: the ranges overlap,
# so raising the threshold refuses real questions first. No constant fixes it.
#   "What are the treatments for Asthma ?" 0.6709  real, answerable
#   "asthma treatment"                     0.6686  real, answerable
#
# So no single top-1 cosine can separate them, and 0.68 only works because
# it happens to land in a 0.004 gap. Fixing this properly needs a better
# signal — a cross-encoder re-rank, or checking that the retrieved document's
# subject actually appears in the query — not a better constant.
SIMILARITY_THRESHOLD = 0.68
TOP_K               = 5       # number of chunks to retrieve

# ── Retrieval shape ──────────────────────────────────────────
# The detected qtype is a PREFERENCE, not a filter. It used to be a hard
# metadata filter, which quietly broke short, natural questions:
# "Dengue symptoms" filtered retrieval to qtype='symptoms', and MedQuAD files
# the readable dengue symptom list under qtype='information' — so the one
# chunk that answered the question was excluded, and the model was handed
# La Crosse encephalitis, Q Fever and a 72-character chunk that was a bare
# question. It refused, correctly. See ProjectGuide §15.
#
# Measured over 15 natural queries when this changed:
#   on-topic chunks 56/75 → 73/75,  usable chunks 54/75 → 64/75,
#   queries with nothing on-topic at all 1 → 0.
CANDIDATE_POOL = TOP_K * 4    # search this many, then re-rank down to TOP_K
QTYPE_BOOST    = 0.05         # cosine bonus for a chunk of the detected qtype

# ── Latency / generation tuning ──────────────────────────────
# gpt-oss-20b is a *reasoning* model: higher effort = more hidden
# "thinking" tokens before the answer = slower. For grounded extraction
# from retrieved context, "low" is plenty and much faster.
REASONING_EFFORT      = "low"
MAX_COMPLETION_TOKENS = 1024   # FAQ answers are short; caps worst-case latency
GENERATION_TEMPERATURE = 0.3   # lower = settles faster + more faithful to context

# The pre-retrieval typo-fix (rewrite_query) adds a second, serial LLM
# round-trip to EVERY query — ~0.46s of the prelude, measured.
#
# MEASURED 2026-12-24. Turning it off is NOT free, and the old comment here
# ("retrieval is fairly robust to minor typos on its own") was simply wrong.
# Against three typo'd questions — "What are the symtoms of asthama?",
# "How is diabetis treted?", "How can I prevnt Type 2 Diabetis?" — raw-text
# retrieval scored below the 0.70 gate and ALL THREE were refused as
# insufficient evidence. With the rewrite on, all three answered correctly.
# MiniLM embeddings do not absorb these misspellings.
#
#   False  → fastest prelude (~0.02s), but typo'd questions get refused.
#   True   → ~0.46s slower on every query, typos handled.   ← CHOSEN
#   Better → rewrite ONLY on gate failure: clean queries pay nothing, typo'd
#            ones pay once and still get answered. See
#            ProjectGuide/WEB_PORT_MIGRATION_PLAN.md §7.3.
#
# Decision 2026-12-24: correctness over latency. Refusing a misspelled
# medical question is a worse failure than answering it 0.46s later.
ENABLE_QUERY_REWRITE  = True

# ── Follow-up questions ──────────────────────────────────────
# The rewriter used to see the question and nothing else, so a follow-up
# was embedded exactly as typed: "How is it treated?" went to FAISS as
# "How is it treated?", matched Stevens-Johnson syndrome at cos 0.5472,
# and was refused. Multi-turn was single-turn for anything with a pronoun.
#
# It now also receives the tail of the conversation and resolves the
# reference before embedding. Still ONE LLM call — the condensing
# instructions ride along with the typo-fixing ones, so this costs no
# extra round-trip.
HISTORY_TURNS = 4     # messages of context (2 exchanges) handed to the rewriter
HISTORY_CHARS = 240   # per message; answers are long and only the topic matters

FALLBACK_RESPONSE = (
    "I do not have enough verified information to answer this question. "
    "Please consult a qualified healthcare professional for accurate medical advice."
)

OUT_OF_DOMAIN_RESPONSE = (
    "This question is beyond my current scope/domain. I am a specialized medical "
    "assistant trained strictly on the NIH MedQuAD dataset and cannot answer "
    "non-healthcare queries."
)

# Similarity score below this = likely out of domain entirely (not just missing data)
# Medical questions with insufficient data: score 0.45–0.69 (close but not enough)
# Completely out of domain (finance, sports, etc.): score 0.00–0.30
OUT_OF_DOMAIN_THRESHOLD = 0.35

# Maps keywords in the user query → MedQuAD qtype
# Used to auto-filter the retriever for better precision
QTYPE_KEYWORD_MAP = {
    "symptoms":         ["symptom", "signs", "feel", "experience", "suffer"],
    "treatment":        ["treat", "treatment", "therapy", "medicine", "medication", "cure", "manage"],
    "prevention":       ["prevent", "prevention", "avoid", "reduce risk", "protect"],
    "causes":           ["cause", "why", "reason", "leads to", "results in"],
    "susceptibility":   ["risk", "at risk", "prone", "vulnerable", "who gets"],
    "exams and tests":  ["diagnose", "diagnosis", "test", "exam", "detect", "check"],
    "inheritance":      ["genetic", "inherit", "hereditary", "family history"],
    "outlook":          ["prognosis", "outlook", "survival", "life expectancy", "recover"],
}


# ─────────────────────────────────────────────
# SYSTEM PROMPT  (modern ChatPromptTemplate)
# Strict grounding — LLM must only use context
# ─────────────────────────────────────────────
SYSTEM_MESSAGE = """You are a Healthcare FAQ Assistant. Your role is to answer medical questions
accurately and safely using ONLY the context provided below.

STRICT RULES:
1. Answer ONLY using information from the context. Do NOT use outside knowledge.
2. If the context does not contain enough information, say exactly:
   "I do not have enough verified information to answer this. Please consult a healthcare professional."
3. Never guess, speculate, or fabricate medical information.
4. Keep your answer clear, concise, and easy to understand for a general audience.
5. If the context contains a list (e.g. symptoms or treatment steps), preserve that structure.

Context:
{context}"""

# ChatPromptTemplate supports multi-turn history natively via MessagesPlaceholder
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_MESSAGE),
    MessagesPlaceholder(variable_name="chat_history"),   # ← multi-turn memory slot
    ("human", "{input}"),
])


# ─────────────────────────────────────────────
# QTYPE DETECTION
# Detects the likely qtype from a user query
# so we can narrow the FAISS search
# ─────────────────────────────────────────────
def detect_qtype(query: str) -> str | None:
    """
    Returns a qtype string if a keyword match is found, else None.

    Example:
        detect_qtype("How do I treat diabetes?") → "treatment"
        detect_qtype("What causes asthma?")       → "causes"
        detect_qtype("Tell me about lupus")        → None  (no filter)
    """
    query_lower = query.lower()
    for qtype, keywords in QTYPE_KEYWORD_MAP.items():
        if any(kw in query_lower for kw in keywords):
            log.info(f"Detected qtype: '{qtype}' for query.")
            return qtype
    log.info("No specific qtype detected — using unfiltered retrieval.")
    return None


# ─────────────────────────────────────────────
# RETRIEVAL + SIMILARITY GATE
# One search decides whether the evidence is good
# enough AND which chunks go to the LLM.
# ─────────────────────────────────────────────
def retrieve_and_gate(vectorstore, query: str, qtype: str | None = None) -> tuple[str, list]:
    """
    ONE search that both judges the query and returns the documents used.

    Returns ("reliable", docs)   — score ≥ 0.70 → answer the question
    Returns ("insufficient", []) — score 0.35–0.69 → medical but missing data
                                   → use FALLBACK_RESPONSE
    Returns ("out_of_domain", [])— score < 0.35 → not medical at all
                                   → use OUT_OF_DOMAIN_RESPONSE

    Score bands (empirically calibrated):
        0.70–1.00 → strong medical match (diabetes, asthma, cancer etc.)
        0.35–0.69 → weak match (rare disease, edge case, missing from dataset)
        0.00–0.34 → no match (stocks, sports, general knowledge)

    Note on FAISS scores:
        FAISS L2 distance with normalize_embeddings=True → range [0, 2]
        cos_sim = 1 - (l2_distance / 2)

    WHY THE SEARCH AND THE GATE ARE THE SAME CALL
    ---------------------------------------------
    They used to be two searches with different rules: the gate searched
    unfiltered, then retrieval searched again with a hard qtype filter. The
    gate could therefore approve a document the retriever went on to discard,
    so "the evidence is reliable" was a statement about text the model never
    saw. `best_doc` below is pinned into the result for exactly this reason —
    the document the verdict rests on is always one the model is given.
    """
    pool = vectorstore.similarity_search_with_score(query, k=CANDIDATE_POOL)

    if not pool:
        return "out_of_domain", []

    scored  = [(doc, 1 - (l2 / 2)) for doc, l2 in pool]
    best_doc, best_cos = max(scored, key=lambda pair: pair[1])

    log.info(f"Top similarity score: {best_cos:.4f} (threshold: {SIMILARITY_THRESHOLD})")

    if best_cos < OUT_OF_DOMAIN_THRESHOLD:
        log.warning(f"Score {best_cos:.4f} — out of domain query detected.")
        return "out_of_domain", []

    if best_cos < SIMILARITY_THRESHOLD:
        log.warning(f"Score {best_cos:.4f} — medical query, insufficient context.")
        return "insufficient", []

    # qtype nudges the ranking; it can no longer exclude anything.
    def rank(pair):
        doc, cos = pair
        matches = qtype is not None and doc.metadata.get("qtype") == qtype
        return cos + (QTYPE_BOOST if matches else 0.0)

    docs = [doc for doc, _ in sorted(scored, key=rank, reverse=True)[:TOP_K]]

    # Keep the promise made above, in the rare case the boost displaces it.
    if all(doc is not best_doc for doc in docs):
        docs = [best_doc] + docs[:TOP_K - 1]

    return "reliable", docs


def is_context_reliable(vectorstore, query: str) -> tuple[str, list]:
    """Backwards-compatible wrapper. Prefer retrieve_and_gate()."""
    return retrieve_and_gate(vectorstore, query)


# ─────────────────────────────────────────────
# LLM SETUP
# ─────────────────────────────────────────────
def get_llm():
    groq_api_key = get_groq_api_key()

    return ChatOpenAI(
        model="openai/gpt-oss-20b",
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=GENERATION_TEMPERATURE,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        top_p=1,
        model_kwargs={"reasoning_effort": REASONING_EFFORT},
    )


# ─────────────────────────────────────────────
# MAIN CHAIN CLASS
# ─────────────────────────────────────────────
# LLM-BASED QUERY REWRITER
# Uses Groq LLM to fix medical typos intelligently.
# Far superior to dictionary spell checkers because:
#   - Understands medical terminology and drug names
#   - Won't "correct" Metformin → Reformation
#   - Won't "correct" Ibuprofen → Improper
#   - Handles complex disease names correctly
# ─────────────────────────────────────────────
TYPO_ONLY_PROMPT = (
    "You are a medical query corrector. Fix any spelling mistakes in the "
    "following user question, especially medical terms, drug names, and "
    "disease names. Return ONLY the corrected question with no explanation. "
    "If it is already correct, return it as is. Do not answer the question."
)

FOLLOW_UP_PROMPT = (
    "You rewrite a user's latest question so that it can be understood on "
    "its own, without the conversation. The result is used to search a "
    "medical reference index, so it must name its subject explicitly.\n\n"
    "Rules:\n"
    "1. If the question refers back to the conversation — 'it', 'that', "
    "'this disease', 'what about children' — replace the reference with "
    "the thing it refers to, taken from the conversation.\n"
    "2. Fix spelling mistakes, especially disease and drug names. Never "
    "'correct' a real drug name: Metformin stays Metformin.\n"
    "3. Keep the user's intent and question type unchanged. Do not answer "
    "it, do not add detail they did not ask for, and do not make it "
    "narrower than they made it.\n"
    "4. If the question already stands on its own, return it unchanged — "
    "a new topic is not a follow-up.\n"
    "5. Return ONLY the rewritten question, with no explanation."
)


def _format_history(history: list) -> str:
    """The tail of the conversation, compact enough to prepend to a prompt."""
    recent = history[-HISTORY_TURNS:]
    lines = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        text = " ".join(str(msg.content).split())
        if len(text) > HISTORY_CHARS:
            text = text[:HISTORY_CHARS] + "…"
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def rewrite_query(query: str, llm, history: list | None = None) -> str:
    """
    Normalises a question before it is embedded.

    Always fixes medical typos. When `history` is non-empty it ALSO resolves
    references against the conversation, so a follow-up becomes a question
    that stands on its own:

        "Asthama"            → "Asthma"
        "diabetis symptons"  → "diabetes symptoms"
        "Metformin"          → "Metformin"            (real drug, untouched)
        "How is it treated?" → "How is glaucoma treated?"   (given context)

    WHY THIS MATTERS MORE THAN IT LOOKS
    -----------------------------------
    Retrieval sees only this string. A pronoun carries no meaning to an
    embedding model, so an unresolved follow-up does not merely retrieve
    worse — it retrieves something unrelated and is then refused by the
    similarity gate. Resolving the reference here is what makes the
    conversation multi-turn at all.

    With no history the prompt is byte-for-byte the old typo-only one, so
    single-turn behaviour is unchanged.
    """
    # Latency switch: skip the extra LLM round-trip entirely when disabled.
    if not ENABLE_QUERY_REWRITE:
        return query

    if history:
        system_prompt = FOLLOW_UP_PROMPT
        user_content = (
            f"Conversation so far:\n{_format_history(history)}\n\n"
            f"Latest question: {query}"
        )
    else:
        system_prompt = TYPO_ONLY_PROMPT
        user_content = query

    try:
        # The corrected question is short — cap tokens so this helper call
        # stays fast and never rambles.
        response = llm.bind(max_completion_tokens=120).invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content)
        ])
        corrected = response.content.strip()

        # A model that ignores "return only the question" can hand back a
        # paragraph, or nothing. Either would be embedded verbatim, so fall
        # back to what the user actually typed.
        if not corrected or len(corrected) > 300:
            log.warning("Query rewrite returned an unusable string — using original.")
            return query

        if corrected.lower() != query.lower():
            log.info(f"Query rewritten: '{query}' → '{corrected}'")

        return corrected

    except Exception as e:
        # If LLM call fails for any reason, fall back to original query
        log.warning(f"Query rewrite failed: {e} — using original query")
        return query


# ─────────────────────────────────────────────
@dataclass
class _Prepared:
    """
    Results of the pipeline prelude, handed from _prepare() to whichever
    generation path runs next — blocking ask() or streaming astream_ask().

    Keeping this in one place is what stops the two paths from drifting
    apart: both get the same rewrite, the same gate decision, the same
    retrieved documents and the same assembled chain.
    """
    query: str                      # after the typo rewrite
    history: list
    t0: float
    t_rewrite: float
    # Retrieval and the gate are one FAISS call now, so they are one
    # measurement — there is no separate "retrieve" phase left to time.
    t_search: float
    refusal: dict | None = None     # a complete response, if the gate declined
    rag_chain: Any = None
    docs: list = field(default_factory=list)

    def refusal_timings(self) -> dict:
        return {
            "rewrite": round(self.t_rewrite - self.t0, 3),
            "search":  round(self.t_search - self.t_rewrite, 3),
            "total":   round(self.t_search - self.t0, 3),
        }

    def full_timings(self, t_gen: float) -> dict:
        return {
            "rewrite":  round(self.t_rewrite - self.t0, 3),
            "search":   round(self.t_search - self.t_rewrite, 3),
            "generate": round(t_gen - self.t_search, 3),
            "total":    round(t_gen - self.t0, 3),
        }

    def sources(self) -> list[dict]:
        """Source attribution from the already-retrieved documents."""
        return [
            {
                "original_question": d.metadata.get("question", "N/A"),
                "qtype":             d.metadata.get("qtype", "N/A"),
                "source":            d.metadata.get("source", "N/A"),
            }
            for d in self.docs
        ]

    def record(self, answer: str) -> list:
        """This turn appended — a NEW list, never mutating the caller's."""
        return self.history + [
            HumanMessage(content=self.query),
            AIMessage(content=answer),
        ]


class HealthcareQAChain:
    def __init__(self):
        log.info("Initializing HealthcareQAChain...")
        self.vectorstore = get_vectorstore()
        self.llm         = get_llm()
        # Modern memory: plain list of HumanMessage / AIMessage objects
        # Replaces the deprecated ConversationBufferMemory
        self.chat_history: list = []
        log.info("Chain ready.")

    def ask(self, query: str, history: list | None = None) -> dict:
        """
        Main entry point. Pass a user question, get back:
        {
            "answer":   str,
            "sources":  list[dict],   # [{question, qtype, source}]
            "fallback": bool,         # True if zero-guessing policy triggered
            "history":  list,         # conversation so far, incl. this turn
            "timings":  dict          # per-stage seconds (same data as the
                                      # [timing] log line; refusal paths omit
                                      # 'retrieve'/'generate' since no
                                      # generation call was made)
        }

        `history` is the conversation as a list of HumanMessage / AIMessage.

        Any caller that serves more than one user MUST pass its own list.
        That includes Streamlit via @st.cache_resource, which hands the SAME
        chain object to every browser session — relying on the instance
        buffer there means every user shares, and leaks, one conversation.

        When omitted, the per-instance buffer is used, so single-user callers
        (the CLI block below, eval.py) keep working unchanged.

        See astream_ask() for the token-streaming counterpart.
        """
        own_buffer = history is None
        history = self.chat_history if own_buffer else history

        prep = self._prepare(query, history)
        if prep.refusal is not None:
            return prep.refusal

        answer = prep.rag_chain.invoke(prep.query)
        t_gen = time.perf_counter()
        if not answer:
            answer = FALLBACK_RESPONSE

        timings = prep.full_timings(t_gen)
        log.info(
            f"[timing] rewrite={timings['rewrite']:.2f}s "
            f"search={timings['search']:.2f}s "
            f"generate={timings['generate']:.2f}s "
            f"total={timings['total']:.2f}s"
        )

        new_history = prep.record(answer)
        if own_buffer:
            self.chat_history = new_history

        return {
            "answer":        answer,
            "sources":       prep.sources(),
            "fallback":      False,
            "fallback_type": None,
            "history":       new_history,
            "timings":       timings,
        }

    async def astream_ask(self, query: str, history: list | None = None):
        """
        Streaming counterpart to ask(). An async generator yielding events:

            {"type": "refusal", ...}          gate declined; no tokens follow
            {"type": "sources", "sources": …} sent BEFORE the first token
            {"type": "token",   "text": str}  one chunk of the answer
            {"type": "done",    ...}          final answer, history, timings

        Only generation is streamed. The prelude (typo rewrite, reliability
        gate, retrieval) is blocking, so it runs in a worker thread to keep
        the event loop free for other requests.

        Note the event ordering: the retrieved documents are known before
        the first token exists, so the UI can render citations while the
        answer is still arriving.
        """
        own_buffer = history is None
        history = self.chat_history if own_buffer else history

        prep = await asyncio.to_thread(self._prepare, query, history)
        if prep.refusal is not None:
            yield {"type": "refusal", **prep.refusal}
            return

        yield {"type": "sources", "sources": prep.sources()}

        pieces: list[str] = []
        async for piece in prep.rag_chain.astream(prep.query):
            if piece:
                pieces.append(piece)
                yield {"type": "token", "text": piece}

        t_gen = time.perf_counter()
        answer = "".join(pieces) or FALLBACK_RESPONSE

        timings = prep.full_timings(t_gen)
        log.info(
            f"[timing] rewrite={timings['rewrite']:.2f}s "
            f"search={timings['search']:.2f}s "
            f"generate={timings['generate']:.2f}s "
            f"total={timings['total']:.2f}s  (streamed)"
        )

        new_history = prep.record(answer)
        if own_buffer:
            self.chat_history = new_history

        yield {
            "type":          "done",
            "answer":        answer,
            "fallback":      False,
            "fallback_type": None,
            "history":       new_history,
            "timings":       timings,
        }

    def _prepare(self, query: str, history: list) -> _Prepared:
        """
        Shared pipeline prelude for ask() and astream_ask():
        typo rewrite → reliability gate → retrieval → LCEL chain assembly.

        Every step here blocks (two Groq round-trips plus a FAISS search),
        so async callers must run it off the event loop.
        """
        t0 = time.perf_counter()

        # 0. LLM query rewrite — fix medical typos AND resolve references to
        #    earlier turns, so what reaches FAISS stands on its own.
        #    Uses the same Groq LLM with a tiny prompt — no extra API needed.
        #    e.g. "Asthama symptons"  → "Asthma symptoms"
        #         "How is it treated?" → "How is glaucoma treated?"
        query = rewrite_query(query, self.llm, history)
        t_rewrite = time.perf_counter()

        # 1. One search: judge the query AND collect the documents.
        #    "reliable"      → proceed to generation, with `docs`
        #    "insufficient"  → medical query but not in our dataset
        #    "out_of_domain" → not a medical query at all
        #
        #    These used to be two separate searches, which let the gate
        #    approve evidence the retriever then dropped. See the note on
        #    retrieve_and_gate().
        status, docs = retrieve_and_gate(
            self.vectorstore, query, qtype=detect_qtype(query)
        )
        t_search = time.perf_counter()

        prep = _Prepared(
            query=query, history=history,
            t0=t0, t_rewrite=t_rewrite, t_search=t_search,
        )

        if status in ("out_of_domain", "insufficient"):
            log.info(
                f"[timing] rewrite={t_rewrite - t0:.2f}s "
                f"search={t_search - t_rewrite:.2f}s "
                f"total={t_search - t0:.2f}s  ({status} — no generation call)"
            )
            prep.refusal = {
                "answer": (OUT_OF_DOMAIN_RESPONSE if status == "out_of_domain"
                           else FALLBACK_RESPONSE),
                "sources":       [],
                "fallback":      True,
                "fallback_type": status,
                # Refusals are deliberately NOT recorded, so they never
                # pollute the context of later turns.
                "history":       history,
                "timings":       prep.refusal_timings(),
            }
            return prep

        # 2. The documents are already in hand, from the same search that
        #    cleared the gate. They serve as both context text and source
        #    attribution.
        prep.docs = docs

        # 3. Pure LCEL chain, langchain_core only:
        #
        #  Input dict
        #    ├─ "context"      ← retrieved chunks, joined into one string
        #    ├─ "input"        ← user query passed through unchanged
        #    └─ "chat_history" ← message list passed through unchanged
        #    ▼
        #  prompt  (fills system + history + human slots)
        #    ▼
        #  self.llm  (GPT-OSS-20B via Groq generates the answer)
        #    ▼
        #  StrOutputParser  (plain string out; streams chunk-by-chunk
        #                    when driven with .astream())
        docs = prep.docs
        prep.rag_chain = (
            {
                "context": RunnableLambda(
                    lambda _: "\n\n".join(d.page_content for d in docs)
                ),
                "input":        RunnablePassthrough(),
                "chat_history": RunnableLambda(lambda _: history),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return prep

    def reset_memory(self):
        """Clears conversation history. Call this to start a fresh session."""
        self.chat_history = []
        log.info("Conversation memory cleared.")


# ─────────────────────────────────────────────
# Quick CLI test — run directly to try the chain
# ─────────────────────────────────────────────
if __name__ == "__main__":
    chain = HealthcareQAChain()

    test_queries = [
        "What are the symptoms of diabetes?",
        "How is diabetes treated?",
        "What are the side effects of paracetamol overdose?",
        "What is the best stock to invest in today?",  # out-of-domain → fallback
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Q: {query}")
        result = chain.ask(query)
        print(f"A: {result['answer']}")
        if result["fallback"]:
            print("⚠️  [Fallback triggered — no reliable context found]")
        else:
            print(f"\n📚 Sources ({len(result['sources'])}):")
            for s in result["sources"]:
                print(f"  - [{s['qtype']}] {s['original_question'][:80]}")
