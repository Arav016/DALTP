# DALTP

DALTP, the **Domain Adaptive LLM Training Platform**, is a practical end-to-end workflow for:

- constructing domain datasets from raw documents
- fine-tuning an open-source LLM with QLoRA
- evaluating `base`, `RAG`, `fine-tuned`, and `fine-tuned + RAG` variants
- reviewing results in a React frontend backed by a FastAPI API
- preparing **Colab-assisted** run bundles

## What Is Implemented

- **Dataset construction**
  - Raw corpus generation from document collections
  - QA-pair generation
  - Instruction-pair generation
- **Training**
  - QLoRA-style fine-tuning of `Llama 3.1 8B`
  - JSON-based trainer configuration
- **RAG support**
  - pgvector-backed retrieval in evaluation and prediction generation
  - Embedding generation through the ingestion layer
- **Evaluation**
  - Held-out benchmark generation from unseen documents
  - Prediction generation for:
    - base
    - rag
    - fine_tuned
    - fine_tuned_rag
  - Scoring with:
    - `ROUGE-L`
    - `BERTScore F1`
    - `Fact Coverage`
- **Frontend + API**
  - React frontend for overview, dataset upload, run building, bundle download, and evaluation review
  - FastAPI backend for serving run summaries, examples, datasets, and generated run bundles
- **Persistent metadata**
  - PostgreSQL-backed users, sessions, datasets, jobs, bundles, and model registry metadata
  - Object-storage-backed datasets, benchmark datasets, evaluation reports, run bundles, and model archives
  - Local filesystem use is limited to disposable temporary scratch during generation, scoring, and archive assembly
- **Authentication**
  - Account creation and sign-in flow for DALTP users
  - Session restore and logout support in the frontend
  - User-scoped uploaded datasets and prepared run bundles
- **Execution mode**
  - Colab-assisted workflow for GPU training handoff
  - Colab kit for generating fine-tuned answers on a free Colab GPU
- **Public mode**
  - Visitors use their own OpenRouter key; the server never stores it
  - Per-account limits, rate-limited sign-up and login, and a monthly cap on hosted BERTScore

## Current Stack

- **Python**
- **PyTorch**
- **Hugging Face Transformers**
- **PEFT / bitsandbytes / TRL**
- **PostgreSQL + pgvector**
- **FastAPI**
- **psycopg / PostgreSQL**
- **React + Vite**

## Repo Structure

```text
DALTP/
|- backend/
|  |- api/
|  |  |- app.py                  # FastAPI app for frontend data + run bundles
|  |  |- bundle_storage.py       # Supabase-backed run bundle storage
|  |  |- dataset_storage.py      # Supabase-backed dataset storage
|  |  |- evaluation_storage.py   # Supabase-backed evaluation report storage
|  |  \- model_storage.py        # Azure Blob-backed adapter storage
|  |- dataset/
|  |  |- dataset_construction/
|  |  |  |- raw_data.py
|  |  |  |- QApair.py
|  |  |  |- Instruction_set.py
|  |  |  \- generated_datasets/
|  |  \- ingestion/
|  |     |- data_ingestion.py
|  |     |- embeddings.py
|  |     \- embed_db.py
|  |- evaluation/
|  |  |- generate_test_benchmark.py
|  |  |- generate_predictions.py
|  |  |- compare_model_outputs.py
|  |  \- modal_service.py
|  \- training/
|     |- trainer.py
|     \- configs/
|- frontend/
|  |- src/
|  |  |- App.jsx
|  |  |- main.jsx
|  |  \- styles.css
|  |- index.html
|  |- package.json
|  \- vite.config.js
|- DALTP_dataset/               # Local document corpus used for experimentation
|- requirements.txt
\- README.md
```

## Core Workflow

### 1. Build datasets

Generate the three dataset types separately:

- **raw corpus**
- **qa dataset**
- **instruction dataset**

This separation matters:

- corpus text helps with domain language
- QA data teaches grounded answering behavior
- instruction data teaches task following and response structure

### 2. Fine-tune the model

The current trainer uses a JSON config such as:

- `backend/training/configs/lora_llama3_8b_instruct.json`

### 3. Build a held-out benchmark

For proper testing, held-out documents should be kept separate from the fine-tuning documents. The evaluation pipeline supports generating benchmark QA data from unseen documents.

### 4. Generate model outputs

Supported modes:

- `base`
- `rag`
- `fine_tuned`
- `fine_tuned_rag`

### 5. Compare the systems

The comparison layer scores predictions against the held-out benchmark using:

- `ROUGE-L`
- `BERTScore F1`
- `Fact Coverage`

### 6. Review through the frontend

The frontend lets you:

- inspect scored runs
- upload datasets
- prepare new training bundles
- download run bundles
- review example benchmark outputs side by side

## Local Development

Install Python dependencies from the repo root:

```bash
pip install -r requirements.txt
```

`requirements-api.txt` is a slimmer set for hosting the API only (no PyTorch). Copy `.env.example` to `.env` and fill it in.

## Backend API

Run the FastAPI backend from the repo root:

```bash
uvicorn backend.api.app:app --reload
```

### OpenRouter keys

DALTP uses **OpenRouter** for dataset generation, embeddings, and `base` / `rag` evaluation.

- **In the web app**, each user adds their own key under **Settings → OpenRouter key**. It is kept in their browser, sent with each request that needs it, used only for that job, and never written to the database, logs, or job files. Users should set a credit limit on the key in OpenRouter.
- **The command-line scripts** use `OPENROUTER_API_KEY` from `.env`.
- The API server ignores `OPENROUTER_API_KEY` unless `DALTP_SERVER_OPENROUTER_KEY_FALLBACK=1`. Only set that on a private install.

Embeddings default to `openai/text-embedding-ada-002` through OpenRouter. Set `DALTP_EMBEDDINGS_PROVIDER=azure` to use Azure OpenAI instead.

### Evaluation

- `base` and `rag`: answered through OpenRouter with the user's key.
- `fine_tuned` and `fine_tuned_rag`: answered on a GPU in one of two ways:
  - **Colab kit (default):** **Download Colab kit** on the Evaluate screen gives a zip with the prompts (RAG context already included), a notebook, and a script. Run it on a free Colab T4 with your adapter, then upload the `answers_*.jsonl` files back to DALTP for scoring.
  - **Modal GPU worker (optional, private installs):** set `MODAL_EVAL_ENDPOINT` to a deployed `backend/evaluation/modal_service.py`. DALTP then sends prompts and a signed adapter URL to Modal.

Scoring:

- `ROUGE-L` and `Fact Coverage` always run on the API server.
- `BERTScore F1` depends on `DALTP_BERTSCORE_BACKEND`:
  - `local`: runs in-process (needs PyTorch).
  - `modal`: runs on a small CPU worker, `backend/evaluation/modal_bertscore.py`, protected by a Modal proxy auth token. Spending is capped by `DALTP_BERTSCORE_MONTHLY_CAP_USD` (default $0.80). When the cap is reached, or the budget can't be checked, BERTScore shows as **Paused** and the other scores still appear.
  - `paused` / `off`: skipped.

Deploy the BERTScore worker and create a proxy auth token in Modal's settings:

```bash
modal deploy backend/evaluation/modal_bertscore.py
```

Then set `DALTP_BERTSCORE_MODAL_URL`, `DALTP_MODAL_PROXY_TOKEN_ID` and `DALTP_MODAL_PROXY_TOKEN_SECRET`.

### Hosting

- **API:** `render.yaml` is a Render Blueprint (free plan). It asks for the database, Supabase, Modal and CORS settings. Do not add `OPENROUTER_API_KEY` to a public deployment.
- **Frontend:** deploy `frontend/` on Vercel with `VITE_API_BASE_URL` set to the API's address, and put the frontend's address in the API's `DALTP_CORS_ORIGINS`. `frontend/vercel.json` adds a strict content security policy.

### Modal GPU worker (optional)

`backend/evaluation/modal_service.py` exposes `POST /generate` for fine-tuned answers on a private install. Deploy it with `modal deploy backend/evaluation/modal_service.py`, with a Modal secret named `daltp-llama` holding `HF_TOKEN`. Adapters are read from Azure Blob model storage (`AZURE_STORAGE_*` settings).

Main API responsibilities:

- user authentication and session validation
- dashboard metrics from scored outputs
- run summaries and example outputs
- dataset registry
- uploaded dataset storage scoped to the signed-in user
- run bundle generation
- bundle download commands scoped to the signed-in user

## Frontend

Run the React frontend:

```bash
cd frontend
npm install
npm run dev
```

## Colab-Assisted Execution

DALTP currently supports a Colab handoff workflow:

- prepare a run bundle in DALTP
- upload or unpack that bundle in Colab
- train the adapter in Colab
- import the finished adapter archive back into Model Registry
