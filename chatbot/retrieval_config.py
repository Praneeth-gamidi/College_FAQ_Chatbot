"""Settings for the local PDF search experiment."""

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3
MIN_COSINE_SIMILARITY = 0.30
DEBUG_RETRIEVAL = True
def validate_settings() -> None:
    """Stop early when retrieval settings cannot produce valid chunks/results."""
    if isinstance(CHUNK_SIZE, bool) or not isinstance(CHUNK_SIZE, int) or CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")
    if (
        isinstance(CHUNK_OVERLAP, bool)
        or not isinstance(CHUNK_OVERLAP, int)
        or CHUNK_OVERLAP < 0
        or CHUNK_OVERLAP >= CHUNK_SIZE
    ):
        raise ValueError("CHUNK_OVERLAP must be at least zero and smaller than CHUNK_SIZE.")
    if isinstance(TOP_K, bool) or not isinstance(TOP_K, int) or TOP_K <= 0:
        raise ValueError("TOP_K must be greater than zero.")
    if (
        isinstance(MIN_COSINE_SIMILARITY, bool)
        or not isinstance(MIN_COSINE_SIMILARITY, (int, float))
        or not 0.0 <= MIN_COSINE_SIMILARITY <= 1.0
    ):
        raise ValueError("MIN_COSINE_SIMILARITY must be between 0.0 and 1.0.")
    if not isinstance(MODEL_NAME, str) or not MODEL_NAME.strip():
        raise ValueError("MODEL_NAME cannot be empty.")


validate_settings()
