"""BERTScore on a small Modal CPU worker.

The DALTP API runs on a free host with too little memory for roberta-large, so
BERTScore runs here instead. It is a CPU function (no GPU), the model is baked
into the image so a cold start only loads it from disk, and the container shuts
down 2 seconds after the last request.

The endpoint requires a Modal proxy auth token: calls without the Modal-Key and
Modal-Secret headers are rejected by Modal before any container starts, so
nobody else can spend the workspace's credit.

Deploy:   modal deploy backend/evaluation/modal_bertscore.py
Then set on the API host:
  DALTP_BERTSCORE_BACKEND=modal
  DALTP_BERTSCORE_MODAL_URL=<the URL modal deploy prints>
  DALTP_MODAL_PROXY_TOKEN_ID / DALTP_MODAL_PROXY_TOKEN_SECRET
      (Modal dashboard, Settings, Proxy Auth Tokens, New token)
"""

from __future__ import annotations

import time

import modal

APP_NAME = "daltp-bertscore"
MODEL_NAME = "roberta-large"
MAX_PAIRS = 800
MAX_CHARS = 4000
MAX_TOKENS = 510
HF_HOME = "/models/huggingface"

app = modal.App(APP_NAME)


def _download_model() -> None:
    from transformers import AutoModel, AutoTokenizer

    AutoTokenizer.from_pretrained(MODEL_NAME)
    AutoModel.from_pretrained(MODEL_NAME)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==4.51.3", "bert-score==0.3.13", "fastapi[standard]>=0.115,<1")
    .env({"HF_HOME": HF_HOME, "TOKENIZERS_PARALLELISM": "false"})
    .run_function(_download_model)
)


@app.function(
    image=image,
    cpu=2.0,
    memory=3072,
    timeout=10 * 60,
    scaledown_window=2,
    max_containers=1,
)
@modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
def score(payload: dict) -> dict:
    from fastapi import HTTPException

    candidates = payload.get("candidates")
    references = payload.get("references")
    if not isinstance(candidates, list) or not isinstance(references, list):
        raise HTTPException(status_code=400, detail="Send 'candidates' and 'references' lists.")
    if len(candidates) != len(references) or not candidates:
        raise HTTPException(status_code=400, detail="'candidates' and 'references' must be non-empty and the same length.")
    if len(candidates) > MAX_PAIRS:
        raise HTTPException(status_code=413, detail=f"At most {MAX_PAIRS} pairs per request.")

    import torch
    from bert_score import score as bertscore_score
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    def truncate(text: object) -> str:
        cleaned = " ".join(str(text or "").split())[:MAX_CHARS]
        token_ids = tokenizer.encode(cleaned, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS)
        return tokenizer.decode(token_ids, skip_special_tokens=True).strip() if token_ids else ""

    started = time.monotonic()
    _, _, f1 = bertscore_score(
        [truncate(text) for text in candidates],
        [truncate(text) for text in references],
        lang="en",
        model_type=MODEL_NAME,
        verbose=False,
        batch_size=8,
    )
    return {
        "f1": [float(value) for value in f1],
        "model": MODEL_NAME,
        "seconds": round(time.monotonic() - started, 2),
    }
