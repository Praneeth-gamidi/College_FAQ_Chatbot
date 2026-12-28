
"""Local semantic search for passages from the college PDF."""

import hashlib
import json
import logging
from pathlib import Path
from typing_extensions import TypedDict

import numpy as np
from fastembed import TextEmbedding

from chatbot.pdf_reader import PDFChunk, extract_pdf_chunks
from chatbot.retrieval_config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MIN_COSINE_SIMILARITY,
    MODEL_NAME,
    TOP_K,
)


PDF_FILE = Path(__file__).resolve().parent.parent / "data" / "piis_college_knowledge_base.pdf"
CACHE_FILE = Path(__file__).resolve().parent / ".cache" / "college_pdf_embeddings.npz"

# Increment when the embedding or chunking behavior changes.
CACHE_VERSION = 3

logger = logging.getLogger(__name__)


class RetrievedPassage(TypedDict):
    text: str
    page: int
    similarity: float


def _cache_metadata(pdf_hash: str) -> dict[str, object]:
    return {
        "version": CACHE_VERSION,
        "pdf_sha256": pdf_hash,
        "model": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


def _pdf_hash() -> str:
    digest = hashlib.sha256()
    with PDF_FILE.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def _read_cache(
    expected_metadata: dict[str, object],
) -> tuple[list[PDFChunk], np.ndarray] | None:
    if not CACHE_FILE.is_file():
        return None

    try:
        with np.load(CACHE_FILE, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata"].item()))
            texts = cache["texts"].astype(str).tolist()
            pages = cache["pages"].astype(int).tolist()
            embeddings = cache["embeddings"].astype(np.float32)

        if metadata != expected_metadata or len(texts) != len(pages):
            return None

        if embeddings.ndim != 2 or len(embeddings) != len(texts):
            return None

        if not np.isfinite(embeddings).all():
            return None

        chunks: list[PDFChunk] = [
            {"text": text, "page": page}
            for text, page in zip(texts, pages)
        ]

        return chunks, embeddings

    except Exception:
        logger.exception("The local embedding cache is invalid; rebuilding it.")
        return None


def _write_cache(
    metadata: dict[str, object],
    chunks: list[PDFChunk],
    embeddings: np.ndarray,
) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = CACHE_FILE.with_name(f"{CACHE_FILE.stem}.tmp.npz")

    np.savez_compressed(
        temporary_file,
        metadata=np.array(json.dumps(metadata)),
        texts=np.array([chunk["text"] for chunk in chunks], dtype=str),
        pages=np.array([chunk["page"] for chunk in chunks], dtype=np.int32),
        embeddings=embeddings.astype(np.float32),
    )

    temporary_file.replace(CACHE_FILE)


def _load_search_index() -> tuple[
    list[PDFChunk],
    np.ndarray | None,
    TextEmbedding | None,
    bool,
]:
    if not PDF_FILE.is_file():
        logger.warning("College PDF is missing: %s", PDF_FILE.name)
        return [], None, None, False

    try:
        metadata = _cache_metadata(_pdf_hash())
    except OSError:
        logger.exception("Could not inspect the college PDF.")
        return [], None, None, False

    try:
        model = TextEmbedding(model_name=MODEL_NAME)

        cached = _read_cache(metadata)

        if cached is not None:
            return cached[0], cached[1], model, True

        chunks = extract_pdf_chunks(PDF_FILE)

        if not chunks:
            logger.warning("The college PDF contains no readable text.")
            return [], None, None, False

        embeddings = np.vstack(
            list(model.embed([chunk["text"] for chunk in chunks]))
        ).astype(np.float32)

        embeddings = _normalize_embeddings(embeddings)

        try:
            _write_cache(metadata, chunks, embeddings)
        except OSError:
            logger.exception("Could not save the local embedding cache.")

        return chunks, embeddings, model, False

    except Exception:
        logger.exception("Could not build the PDF embedding index.")
        return [], None, None, False


PDF_CHUNKS, PDF_EMBEDDINGS, EMBEDDING_MODEL, CACHE_REUSED = (
    _load_search_index()
)


def retrieve_passages(question: str) -> list[RetrievedPassage]:
    """Return the best passages above the configured cosine similarity threshold."""

    normalized_question = " ".join(question.split())

    if (
        not normalized_question
        or PDF_EMBEDDINGS is None
        or EMBEDDING_MODEL is None
    ):
        return []

    try:
        question_embedding = np.asarray(
            list(EMBEDDING_MODEL.query_embed([normalized_question]))[0],
            dtype=np.float32,
        )

        question_embedding = question_embedding / max(
            float(np.linalg.norm(question_embedding)),
            1e-12,
        )

        similarities = PDF_EMBEDDINGS @ question_embedding

    except Exception:
        logger.exception("Could not search the PDF index for a question.")
        return []

    ranked_indexes = np.argsort(similarities)[::-1]
    for rank, index in enumerate(ranked_indexes[:5], start=1):
        chunk = PDF_CHUNKS[int(index)]
        similarity = float(similarities[int(index)])

        print(
            f"DEBUG rank={rank} page={chunk['page']} "
            f"similarity={similarity:.4f}\n{chunk['text']}\n"
        )

    passages: list[RetrievedPassage] = []

    for index in ranked_indexes:
        similarity = float(similarities[int(index)])

        if similarity < MIN_COSINE_SIMILARITY:
            break

        chunk = PDF_CHUNKS[int(index)]

        passages.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "similarity": similarity,
        })

        if len(passages) >= TOP_K:
            break

    return passages
