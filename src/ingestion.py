"""
ingestion.py — MedQuAD RAG Ingestion Pipeline
Dataset: keivalya/MedQuad-MedicalQnADataset (HuggingFace)
Columns: qtype | Question | Answer
"""

import os
import logging
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding
from langchain_community.vectorstores import FAISS

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET_NAME    = "keivalya/MedQuad-MedicalQnADataset"
# Absolute path anchored to THIS file's directory, so the prebuilt index is
# always found regardless of the working directory the app is launched from.
# (A bare relative path only resolved correctly when the app chdir'd into src/.)
FAISS_INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "faiss_index")
EMBEDDING_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE    = 700
CHUNK_OVERLAP = 100
MIN_CHUNK_LEN = 60    # discard near-empty chunks
MAX_CHUNK_LEN = 1500  # discard runaway chunks

# question types where the FULL answer should stay as one chunk
# (short, structured answers — splitting breaks their meaning)
NO_SPLIT_QTYPES = {"treatment", "prevention", "exams and tests"}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────────
class ONNXEmbeddings(Embeddings):
    """
    all-MiniLM-L6-v2 through ONNX Runtime instead of sentence-transformers.

    Same model, same weights, no PyTorch. torch accounted for nearly all of
    the container image and most of its resident memory, while only ever
    being used to run this one small encoder on CPU.

    The swap is safe for the EXISTING index because the two encoders agree
    to within float32 rounding noise — measured at 1.5e-07 maximum absolute
    difference per component. Across a sample of real queries the top-5
    documents were identical, the largest similarity difference was
    1.2e-07, and no gate verdict changed. So vectors already in the index
    stay valid and it does NOT need rebuilding.

    fastembed L2-normalises this model's output itself, which is what the
    old encode_kwargs={"normalize_embeddings": True} was asking for, and is
    required for the cosine conversion in chain.py to hold.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL, batch_size: int = 64):
        self._model = TextEmbedding(model_name=model_name)
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in
                self._model.embed(list(texts), batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return list(self._model.embed([text]))[0].tolist()


_embeddings: ONNXEmbeddings | None = None


def get_embeddings() -> ONNXEmbeddings:
    """One encoder per process: loading the ONNX session is not free."""
    global _embeddings
    if _embeddings is None:
        log.info(f"Loading embedding model (ONNX): {EMBEDDING_MODEL}")
        _embeddings = ONNXEmbeddings()
    return _embeddings


# ─────────────────────────────────────────────
# STEP 1: Load dataset
# ─────────────────────────────────────────────
def load_medquad():
    # Imported here, not at module scope, because this is the only place it
    # is used and only index BUILDING needs it. Serving loads an index that
    # already exists, so the deployed container can skip `datasets`
    # entirely — and with it pyarrow and a large dependency tree.
    from datasets import load_dataset

    log.info(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, split="train")
    log.info(f"Loaded {len(dataset)} rows.")
    return dataset


# ─────────────────────────────────────────────
# STEP 2: Convert rows → LangChain Documents
# Each row becomes a Document where the content
# is a combined Q+A block (improves retrieval context)
# ─────────────────────────────────────────────
def build_documents(dataset):
    docs = []
    skipped = 0

    for idx, row in enumerate(dataset):
        qtype    = (row.get("qtype") or "general").strip().lower()
        question = (row.get("Question") or "").strip()
        answer   = (row.get("Answer") or "").strip()

        # Skip rows with missing answer
        if not answer or len(answer) < MIN_CHUNK_LEN:
            skipped += 1
            continue

        # Combine Q+A so the retriever gets full context
        content = f"Question: {question}\nAnswer: {answer}"

        docs.append(Document(
            page_content=content,
            metadata={
                "qtype":        qtype,       # e.g. "symptoms", "treatment"
                "question":     question,    # original question (useful for RAGAS)
                "source":       DATASET_NAME,
                "row_index":    idx,
                "answer_len":   len(answer),
            }
        ))

    log.info(f"Built {len(docs)} documents. Skipped {skipped} empty rows.")
    return docs


# ─────────────────────────────────────────────
# STEP 3: Smart chunking
# — Short/structured qtypes: keep whole (no split)
# — Long answers (symptoms, susceptibility): chunk
# ─────────────────────────────────────────────
def chunk_documents(docs):
    # Imported here rather than at module scope. langchain_text_splitters'
    # __init__ eagerly imports SentenceTransformersTokenTextSplitter, which
    # drags in sentence-transformers and therefore torch — the very thing
    # the ONNX encoder above exists to avoid. Importing the submodule does
    # not help, since Python runs the package __init__ either way. Chunking
    # only happens while BUILDING the index, so the serving path never pays
    # for it.
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )

    chunked = []
    for doc in docs:
        qtype = doc.metadata.get("qtype", "")

        # For structured short-answer types, keep the document whole
        if qtype in NO_SPLIT_QTYPES or len(doc.page_content) <= CHUNK_SIZE:
            chunked.append(doc)
        else:
            splits = splitter.split_documents([doc])
            # Propagate all metadata to every child chunk
            for i, chunk in enumerate(splits):
                chunk.metadata["chunk_index"] = i
                chunk.metadata["total_chunks"] = len(splits)
                chunked.append(chunk)

    log.info(f"Total chunks after splitting: {len(chunked)}")
    return chunked


# ─────────────────────────────────────────────
# STEP 4: Validate — remove noise chunks
# ─────────────────────────────────────────────
NOISE_PREFIXES = (
    "click here", "see also", "references", "for more information",
    "last reviewed", "source:", "related topics",
)

def validate_chunks(chunks):
    valid = []
    for chunk in chunks:
        text = chunk.page_content.strip()
        length = len(text)

        if length < MIN_CHUNK_LEN or length > MAX_CHUNK_LEN:
            continue
        if any(text.lower().startswith(p) for p in NOISE_PREFIXES):
            continue

        valid.append(chunk)

    removed = len(chunks) - len(valid)
    log.info(f"Validation: kept {len(valid)} chunks, removed {removed} noisy chunks.")
    return valid


# ─────────────────────────────────────────────
# STEP 5: Embed + Index in FAISS
# ─────────────────────────────────────────────
def build_vectorstore(chunks):
    embeddings = get_embeddings()

    log.info("Building FAISS index — this may take a few minutes...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, embeddings


# ─────────────────────────────────────────────
# STEP 6: Save / Load (idempotent)
# ─────────────────────────────────────────────
def get_vectorstore(force_rebuild=False):
    """
    Returns a FAISS vectorstore.
    Loads from disk if already built; rebuilds if not or force_rebuild=True.
    """
    embeddings = get_embeddings()

    if not force_rebuild and os.path.exists(FAISS_INDEX_PATH):
        log.info(f"Loading existing FAISS index from: {FAISS_INDEX_PATH}")
        return FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    # Full rebuild
    dataset    = load_medquad()
    docs       = build_documents(dataset)
    chunks     = chunk_documents(docs)
    chunks     = validate_chunks(chunks)
    vectorstore, _ = build_vectorstore(chunks)

    os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
    vectorstore.save_local(FAISS_INDEX_PATH)
    log.info(f"FAISS index saved to: {FAISS_INDEX_PATH}")

    return vectorstore


# ─────────────────────────────────────────────
# STEP 7: Filtered retriever (bonus utility)
# Use in chain.py to restrict search by qtype
# ─────────────────────────────────────────────
def get_filtered_retriever(vectorstore, qtype_filter: str = None, k: int = 5):
    """
    Returns a retriever. If qtype_filter is provided, only returns
    chunks of that question type (e.g. 'symptoms', 'treatment').

    Usage in chain.py:
        retriever = get_filtered_retriever(vectorstore, qtype_filter="treatment")
    """
    search_kwargs = {"k": k}

    if qtype_filter:
        search_kwargs["filter"] = {"qtype": qtype_filter}

    return vectorstore.as_retriever(search_kwargs=search_kwargs)


# ─────────────────────────────────────────────
# Entry point — run directly to build index
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MedQuAD Ingestion Pipeline")
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force rebuild the FAISS index even if it exists"
    )
    args = parser.parse_args()

    vectorstore = get_vectorstore(force_rebuild=args.rebuild)

    # Quick sanity check
    test_query = "What are the symptoms of diabetes?"
    results = vectorstore.similarity_search_with_score(test_query, k=3)

    print("\n--- Sanity Check ---")
    for doc, score in results:
        print(f"[score: {score:.4f}] [{doc.metadata.get('qtype')}] {doc.page_content[:120]}...")

    print("\n✅ Ingestion complete.")