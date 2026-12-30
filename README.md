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

## Backend API

Run the FastAPI backend from the repo root:

```bash
uvicorn backend.api.app:app --reload
```

### OpenRouter Generation Setup

DALTP uses **OpenRouter** for QA / instruction / benchmark generation through its OpenAI-compatible API.

Set these environment variables in your backend environment:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_API_BASE=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openrouter/auto
```

Notes:

- this is only for the **generation** path
- embeddings for pgvector / RAG can still remain on your Azure embeddings setup
- the dataset construction backend talks to OpenRouter through the standard OpenAI-compatible client path

### Evaluation Providers

DALTP's evaluation pipeline now assumes this split:

- `base` and `rag`
  - OpenRouter-backed inference
- `fine_tuned` and `fine_tuned_rag`
  - Modal-backed inference using a fine-tuned adapter stored in DALTP-managed Azure Blob model storage

Set these backend environment variables for evaluation:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_API_BASE=https://openrouter.ai/api/v1
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct
MODAL_EVAL_ENDPOINT=https://your-modal-app-url/generate
DATABASE_URL=your_postgres_connection_url
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key
SUPABASE_DATASETS_BUCKET=datasets
SUPABASE_EVALUATIONS_BUCKET=evaluations
SUPABASE_RUN_BUNDLES_BUCKET=run-bundles
DALTP_CORS_ORIGINS=https://your-frontend-domain.com
AZURE_STORAGE_CONNECTION_STRING=your_connection_string_here
AZURE_STORAGE_CONTAINER_NAME=model-adapters
AZURE_STORAGE_ACCOUNT_NAME=your_storage_account_name
AZURE_STORAGE_ACCOUNT_KEY=your_storage_account_key
```

For fine-tuned evaluation:

- the selected Model Registry artifact must have a stored adapter archive in Azure Blob-backed model storage
- DALTP sends prompts plus a temporary signed adapter URL to Modal
- Modal downloads the adapter archive, attaches it to the base model, and returns predictions

### Modal Evaluation Service

The repo now includes a Modal worker at:

- `backend/evaluation/modal_service.py`

This service exposes:

- `POST /generate`

Expected high-level request shape:

```json
{
  "mode": "fine_tuned",
  "base_model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
  "adapter": {
    "url": "https://your-signed-azure-blob-url",
    "cache_key": "models/user-id/model-id/model_artifact.zip"
  },
  "generation": {
    "max_new_tokens": 256,
    "temperature": 0.0
  },
  "samples": [
    {
      "id": "sample_1",
      "prompt": "..."
    }
  ]
}
```

Expected response shape:

```json
{
  "predictions": [
    {
      "id": "sample_1",
      "prediction": "..."
    }
  ]
}
```

To deploy the Modal service, use Modal from the repo root:

```bash
modal deploy backend/evaluation/modal_service.py
```

Before deploying, make sure the Modal environment can access:

- a Modal secret named `daltp-llama`
- inside that secret, a Hugging Face token exposed as `HF_TOKEN` for gated/private base models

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
