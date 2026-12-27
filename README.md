# College PDF FAQ Chatbot

A local experiment using FastAPI, Sentence Transformers, and Groq. It searches the fictional/sample college knowledge-base PDF, shows which passages it found, and lets you inspect similarity scores and timings. It does not use a database or frontend framework.

> **Important:** The PDF content is sample information. Check the PDF itself before relying on any answer.

## How the files fit together

- `app.py` serves the chat page and API, measures retrieval and answer-generation time, and sends selected passages to Groq.
- `chatbot/pdf_reader.py` extracts text page by page and splits it into overlapping chunks.
- `chatbot/bot_logic.py` creates and searches a local Sentence Transformers embedding index. It caches the chunk text, pages, and embeddings in `chatbot/.cache/`.
- `chatbot/retrieval_config.py` contains the model and retrieval settings.
- `templates/index.html`, `static/style.css`, and `static/script.js` make the chat interface and expandable retrieval details.
- `data/piis_college_knowledge_base.pdf` is the local source document.

## Retrieval settings

Edit `chatbot/retrieval_config.py`:

- `MODEL_NAME`: embedding model (default `sentence-transformers/all-MiniLM-L6-v2`).
- `CHUNK_SIZE`: maximum chunk length in characters (default `800`).
- `CHUNK_OVERLAP`: repeated characters between neighboring chunks (default `150`).
- `TOP_K`: maximum passages sent to Groq (default `3`).
- `MIN_COSINE_SIMILARITY`: minimum cosine similarity for a passage to be selected (default `0.30`, a provisional starting point).

The settings are checked when Python imports the file. The overlap must be smaller than the chunk size; top-k must be positive; similarity must be between 0 and 1.

If you change the PDF, model name, chunk size, or overlap, the index fingerprint changes and the cache is rebuilt the next time the app starts. To force a rebuild manually, stop the server and remove the cached file:

```powershell
Remove-Item .\chatbot\.cache\college_pdf_embeddings.npz
```

The cache is local and ignored by Git. Changing top-k or the similarity threshold does not require rebuilding embeddings.

## Windows setup

Open PowerShell in this project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first run downloads the embedding model to Sentence Transformers' local model cache. This is separate from the PDF embedding cache.

## Run locally

```powershell
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8877
```

Open <http://127.0.0.1:8877>. Stop the server with `Ctrl+C`.

## What to expect in the chat

After an answer, expand **How this answer was found** to see:

- Each selected PDF passage and its page number.
- Its cosine similarity score, clearly labeled as similarity—not confidence.
- Retrieval time and Groq generation time separately.
- Whether Groq was skipped, and why.
- Whether the embedding cache was reused or built for this server start.

An unrelated question should show no selected passages and say Groq was skipped because nothing met the similarity threshold.

The API continues to return `answer` and includes the retrieval details alongside it. For example:

```json
{
  "answer": "PIIS runs 28 buses on routes across Hyderabad and nearby towns (Page 6).",
  "passages": [
    {
      "text": "Example text from the PDF",
      "page": 6,
      "similarity": 0.62
    }
  ],
  "retrieval_time_ms": 12.4,
  "generation_time_ms": 340.2,
  "groq_skipped": false,
  "groq_status": "Groq answered using the selected passages.",
  "index_cache_reused": true
}
```
Live Demo Available at: <https://college-faq-chatbot-kpdw.onrender.com/> 
