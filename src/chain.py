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
import logging
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from ingestion import get_vectorstore, get_filtered_retriever
from config import get_groq_api_key

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.70   # below this score → trigger fallback
TOP_K               = 5       # number of chunks to retrieve

# ── Latency / generation tuning ──────────────────────────────
# gpt-oss-20b is a *reasoning* model: higher effort = more hidden
# "thinking" tokens before the answer = slower. For grounded extraction
# from retrieved context, "low" is plenty and much faster.
REASONING_EFFORT      = "low"
MAX_COMPLETION_TOKENS = 1024   # FAQ answers are short; caps worst-case latency
GENERATION_TEMPERATURE = 0.3   # lower = settles faster + more faithful to context

# The pre-retrieval typo-fix (rewrite_query) adds a second, serial LLM
# round-trip to EVERY query. Set to False for the lowest possible latency
# (retrieval is fairly robust to minor typos on its own).
ENABLE_QUERY_REWRITE  = True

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
# SIMILARITY GATE
# Checks if retrieved docs are relevant enough
# before passing them to Gemini
# ─────────────────────────────────────────────
def is_context_reliable(vectorstore, query: str) -> tuple[str, list]:
    """
    Runs a similarity search and classifies the query into 3 states:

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
    """
    results = vectorstore.similarity_search_with_score(query, k=TOP_K)

    if not results:
        return "out_of_domain", []

    top_score = results[0][1]
    cos_sim   = 1 - (top_score / 2)

    log.info(f"Top similarity score: {cos_sim:.4f} (threshold: {SIMILARITY_THRESHOLD})")

    if cos_sim >= SIMILARITY_THRESHOLD:
        docs = [doc for doc, _ in results]
        return "reliable", docs

    if cos_sim >= OUT_OF_DOMAIN_THRESHOLD:
        log.warning(f"Score {cos_sim:.4f} — medical query, insufficient context.")
        return "insufficient", []

    log.warning(f"Score {cos_sim:.4f} — out of domain query detected.")
    return "out_of_domain", []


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
def rewrite_query(query: str, llm) -> str:
    """
    Uses the LLM to fix typos and clarify medical queries before retrieval.
    Returns the corrected query — or the original if already correct.

    Examples:
        "Asthama"          → "Asthma"
        "diabetis symptons"→ "diabetes symptoms"
        "Metformin" (correct drug name) → "Metformin" (unchanged)
    """
    # Latency switch: skip the extra LLM round-trip entirely when disabled.
    if not ENABLE_QUERY_REWRITE:
        return query

    system_prompt = (
        "You are a medical query corrector. Fix any spelling mistakes in the "
        "following user question, especially medical terms, drug names, and "
        "disease names. Return ONLY the corrected question with no explanation. "
        "If it is already correct, return it as is. Do not answer the question."
    )

    try:
        # The corrected question is short — cap tokens so this helper call
        # stays fast and never rambles.
        response = llm.bind(max_completion_tokens=120).invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ])
        corrected = response.content.strip()

        if corrected.lower() != query.lower():
            log.info(f"Query rewritten: '{query}' → '{corrected}'")

        return corrected

    except Exception as e:
        # If LLM call fails for any reason, fall back to original query
        log.warning(f"Query rewrite failed: {e} — using original query")
        return query


# ─────────────────────────────────────────────
class HealthcareQAChain:
    def __init__(self):
        log.info("Initializing HealthcareQAChain...")
        self.vectorstore = get_vectorstore()
        self.llm         = get_llm()
        # Modern memory: plain list of HumanMessage / AIMessage objects
        # Replaces the deprecated ConversationBufferMemory
        self.chat_history: list = []
        log.info("Chain ready.")

    def ask(self, query: str) -> dict:
        """
        Main entry point. Pass a user question, get back:
        {
            "answer":   str,
            "sources":  list[dict],   # [{question, qtype, source}]
            "fallback": bool          # True if zero-guessing policy triggered
        }
        """
        t0 = time.perf_counter()

        # 0. LLM query rewrite — fix medical typos before embedding
        #    Uses the same Groq LLM with a tiny prompt — no extra API needed
        #    e.g. "Asthama symptons" → "Asthma symptoms"
        query = rewrite_query(query, self.llm)
        t_rewrite = time.perf_counter()

        # 1. Check context reliability — returns one of three states:
        #    "reliable"     → proceed to generation
        #    "insufficient" → medical query but not in our dataset
        #    "out_of_domain"→ not a medical query at all
        status, docs = is_context_reliable(self.vectorstore, query)
        t_gate = time.perf_counter()

        if status == "out_of_domain":
            log.info(
                f"[timing] rewrite={t_rewrite - t0:.2f}s "
                f"gate={t_gate - t_rewrite:.2f}s "
                f"total={t_gate - t0:.2f}s  (out_of_domain — no generation call)"
            )
            return {
                "answer":   OUT_OF_DOMAIN_RESPONSE,
                "sources":  [],
                "fallback": True,
                "fallback_type": "out_of_domain",
            }

        if status == "insufficient":
            log.info(
                f"[timing] rewrite={t_rewrite - t0:.2f}s "
                f"gate={t_gate - t_rewrite:.2f}s "
                f"total={t_gate - t0:.2f}s  (insufficient — no generation call)"
            )
            return {
                "answer":   FALLBACK_RESPONSE,
                "sources":  [],
                "fallback": True,
                "fallback_type": "insufficient",
            }

        # 2. Detect qtype and get appropriate retriever
        qtype     = detect_qtype(query)
        retriever = get_filtered_retriever(
            self.vectorstore,
            qtype_filter=qtype,
            k=TOP_K
        )

        # 3. Build pure LCEL chain using only langchain_core
        #
        #  How the pipe works step by step:
        #
        #  Input dict
        #    │
        #    ├─ "context"      ← retriever fetches docs → format_docs joins them
        #    ├─ "input"        ← user query passed through unchanged
        #    └─ "chat_history" ← message list passed through unchanged
        #    │
        #    ▼
        #  prompt   (ChatPromptTemplate fills system + history + human slots)
        #    ▼
        #  self.llm (Gemini generates the answer)
        #    ▼
        #  StrOutputParser (extracts plain string from AIMessage)

        def format_docs(docs):
            """Joins retrieved chunk texts into one context string."""
            return "\n\n".join(doc.page_content for doc in docs)

        # We need docs for both context text AND source attribution later,
        # so retrieve once and store in a shared variable
        retrieved_docs = retriever.invoke(query)
        t_retrieve = time.perf_counter()

        rag_chain = (
            {
                "context":      RunnableLambda(lambda _: format_docs(retrieved_docs)),
                "input":        RunnablePassthrough(),
                "chat_history": RunnableLambda(lambda _: self.chat_history),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

        # 4. Run
        answer = rag_chain.invoke(query)
        t_gen = time.perf_counter()
        if not answer:
            answer = FALLBACK_RESPONSE

        # Per-query latency breakdown (shows in the terminal running the app)
        log.info(
            f"[timing] rewrite={t_rewrite - t0:.2f}s "
            f"gate={t_gate - t_rewrite:.2f}s "
            f"retrieve={t_retrieve - t_gate:.2f}s "
            f"generate={t_gen - t_retrieve:.2f}s "
            f"total={t_gen - t0:.2f}s"
        )

        # 5. Update memory with this turn
        self.chat_history.append(HumanMessage(content=query))
        self.chat_history.append(AIMessage(content=answer))

        # 6. Extract source attribution from already-retrieved docs
        source_docs = retrieved_docs
        sources = [
            {
                "original_question": doc.metadata.get("question", "N/A"),
                "qtype":             doc.metadata.get("qtype", "N/A"),
                "source":            doc.metadata.get("source", "N/A"),
            }
            for doc in source_docs
        ]

        return {
            "answer":        answer,
            "sources":       sources,
            "fallback":      False,
            "fallback_type": None,
        }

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
