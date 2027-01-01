from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Marks this process (and the child processes it starts) as the API server, so
# the visitor-key rules in backend/credentials.py apply. Set before the other
# DALTP modules are imported.
os.environ["DALTP_API_SERVER"] = "1"

from backend import credentials
from backend.api import bundle_storage, db_store, dataset_storage, evaluation_storage, model_storage
from backend.dataset.dataset_construction import Instruction_set, QApair, raw_data
from backend.dataset.ingestion import data_ingestion
from backend.dataset.ingestion import embed_db, embeddings as embeddings_module
from backend.evaluation import colab_kit, generate_predictions, generate_test_benchmark
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field


API_DIR = Path(__file__).resolve().parent
RUN_MANIFEST_FILE = "daltp_run.json"

BACKEND_DIR = API_DIR.parent
ROOT_DIR = BACKEND_DIR.parent
TRAINING_CONFIG_PATH = BACKEND_DIR / "training" / "configs" / "lora_llama3_8b_instruct.json"
DEFAULT_GENERATION_API_BASE = QApair.default_generation_api_base()
DEFAULT_GENERATION_MODEL = QApair.default_generation_model()
DEFAULT_EVALUATION_OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL") or "meta-llama/llama-3.1-8b-instruct"
UPLOADED_DATASET_EXTENSIONS = {".json", ".jsonl", ".csv", ".txt"}


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


# Limits for a public deployment. Each can be raised with its environment variable.
MAX_REQUEST_MB = env_int("DALTP_MAX_REQUEST_MB", 20)
MAX_FILES_PER_UPLOAD = env_int("DALTP_MAX_FILES_PER_UPLOAD", 20)
MAX_DATASETS_PER_USER = env_int("DALTP_MAX_DATASETS_PER_USER", 25)
MAX_EVAL_RUNS_PER_USER = env_int("DALTP_MAX_EVAL_RUNS_PER_USER", 40)
MAX_BUNDLES_PER_USER = env_int("DALTP_MAX_BUNDLES_PER_USER", 20)
MAX_BENCHMARK_SAMPLES = env_int("DALTP_MAX_BENCHMARK_SAMPLES", 200)
MAX_PREDICTION_FILE_MB = env_int("DALTP_MAX_PREDICTION_FILE_MB", 5)
MAX_PREDICTION_CHARS = 20_000
MAX_CONCURRENT_JOBS = env_int("DALTP_MAX_CONCURRENT_JOBS", 2)
SESSION_IDLE_DAYS = env_int("DALTP_SESSION_IDLE_DAYS", 30)
JOB_SLOTS = threading.BoundedSemaphore(max(1, MAX_CONCURRENT_JOBS))
MODEL_NAME_PATTERN = r"^[A-Za-z0-9._:/@+-]{2,120}$"

# BERTScore on the Modal worker is paid from the workspace's monthly Modal credit.
BERTSCORE_METER = "modal_bertscore"
BERTSCORE_MONTHLY_CAP_USD = env_float("DALTP_BERTSCORE_MONTHLY_CAP_USD", 0.80)
# Modal CPU pricing for 2 cores and 3 GiB, plus about 30% headroom.
MODAL_USD_PER_SECOND = env_float("DALTP_MODAL_USD_PER_SECOND", 0.000043)
BERTSCORE_FIXED_SECONDS = env_float("DALTP_BERTSCORE_FIXED_SECONDS", 90)
BERTSCORE_SECONDS_PER_PAIR = env_float("DALTP_BERTSCORE_SECONDS_PER_PAIR", 1.0)
MODAL_IDLE_SECONDS = 2.0

class RegisterPayload(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=160)
    password: str = Field(min_length=8, max_length=128)


class LoginPayload(BaseModel):
    email: str = Field(min_length=5, max_length=160)
    password: str = Field(min_length=8, max_length=128)


class DatasetUploadFile(BaseModel):
    name: str
    content: str
    encoding: str = "base64"
    size: int | None = None
    mimeType: str | None = None
    relativePath: str | None = None


class DatasetUploadPayload(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    kind: str = Field(pattern="^(qa|instruction|benchmark|corpus)$")
    files: list[DatasetUploadFile] = Field(min_length=1, max_length=MAX_FILES_PER_UPLOAD)


class DatasetGeneratePayload(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    kind: str = Field(pattern="^(qa|instruction|benchmark|corpus)$")
    files: list[DatasetUploadFile] = Field(default_factory=list, max_length=MAX_FILES_PER_UPLOAD)
    corpusDatasetId: str | None = None
    chunkSize: int = Field(default=1000, ge=200, le=20000)
    chunkOverlap: int = Field(default=150, ge=0, le=5000)
    qaNumPairs: int = Field(default=4, ge=1, le=50)
    qaChunkSize: int = Field(default=2500, ge=200, le=20000)
    qaChunkOverlap: int = Field(default=150, ge=0, le=5000)
    qaMaxContextsPerDocument: int | None = Field(default=2, ge=1, le=50)
    instructionContextSize: int = Field(default=2500, ge=200, le=20000)
    instructionContextOverlap: int = Field(default=150, ge=0, le=5000)
    instructionMaxContextsPerDocument: int | None = Field(default=2, ge=1, le=50)
    taskTypes: list[str] | None = Field(default=None, max_length=10)
    modelName: str = Field(default=DEFAULT_GENERATION_MODEL, pattern=MODEL_NAME_PATTERN)
    # Ignored by the server (it always calls OpenRouter); kept so older clients still work.
    apiBase: str = DEFAULT_GENERATION_API_BASE
    ingestToPgvector: bool = False
    collectionName: str | None = Field(default=None, max_length=120)


class DatasetVectorIngestPayload(BaseModel):
    collectionName: str = Field(min_length=2, max_length=120)
    chunkSize: int = Field(default=1000, ge=200, le=20000)
    chunkOverlap: int = Field(default=150, ge=0, le=5000)


class BenchmarkGenerationPayload(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    qaGenerationModel: str = Field(default=DEFAULT_GENERATION_MODEL, pattern=MODEL_NAME_PATTERN)
    qaApiBase: str = DEFAULT_GENERATION_API_BASE
    numPairs: int = Field(default=10, ge=1, le=50)
    chunkSize: int = Field(default=5000, ge=200, le=20000)
    chunkOverlap: int = Field(default=200, ge=0, le=5000)
    maxContextsPerDocument: int | None = Field(default=None, ge=1, le=50)


class ManualConfigPayload(BaseModel):
    learningRate: float | None = None
    epochs: int | None = None
    batchSize: int | None = None
    gradientAccumulationSteps: int | None = None
    maxLength: int | None = None
    dtype: str | None = None
    loadIn4bit: bool | None = None


class RunBundlePayload(BaseModel):
    runName: str = Field(min_length=2, max_length=120)
    executionMode: str = Field(default="colab", pattern="^colab$")
    baseModel: str
    peftMethod: str = Field(pattern="^(qlora|lora)$")
    loraRank: int
    qaDatasetId: str
    instructionDatasetId: str
    configMode: str = Field(pattern="^(preset|manual|upload)$")
    presetId: str | None = None
    manualConfig: ManualConfigPayload | None = None
    uploadedConfigText: str | None = None


class ModelImportPayload(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    source: str = Field(default="imported", pattern="^imported$")
    baseModel: str = Field(min_length=2, max_length=200)
    peftMethod: str = Field(pattern="^(qlora|lora)$")
    loraRank: int | None = None
    files: list[DatasetUploadFile] = Field(min_length=1, max_length=MAX_FILES_PER_UPLOAD)


class EvaluationJobPayload(BaseModel):
    runName: str = Field(min_length=2, max_length=120)
    benchmarkMode: str = Field(default="existing", pattern="^(existing|generate)$")
    benchmarkDatasetId: str | None = None
    corpusDatasetId: str | None = None
    modelId: str | None = None
    runBase: bool = True
    runRag: bool = True
    runFineTuned: bool = True
    runFineTunedRag: bool = True
    # Where fine-tuned answers come from: "colab" (the visitor generates them
    # with the Colab kit and uploads them here) or "modal" (DALTP's own GPU
    # worker, only when MODAL_EVAL_ENDPOINT is configured).
    fineTunedSource: str = Field(default="colab", pattern="^(colab|modal)$")
    fineTunedPredictions: DatasetUploadFile | None = None
    fineTunedRagPredictions: DatasetUploadFile | None = None
    topK: int = Field(default=3, ge=1, le=10)
    maxNewTokens: int = Field(default=256, ge=16, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    qaGenerationModel: str = Field(default=DEFAULT_GENERATION_MODEL, pattern=MODEL_NAME_PATTERN)
    qaApiBase: str = DEFAULT_GENERATION_API_BASE
    numPairs: int = Field(default=10, ge=1, le=50)
    chunkSize: int = Field(default=5000, ge=200, le=20000)
    chunkOverlap: int = Field(default=200, ge=0, le=5000)


class ColabKitPayload(BaseModel):
    benchmarkDatasetId: str = Field(min_length=1)
    corpusDatasetId: str | None = None
    modes: list[str] = Field(min_length=1, max_length=2)
    topK: int = Field(default=3, ge=1, le=10)
    maxNewTokens: int = Field(default=256, ge=16, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    baseModel: str = Field(default="meta-llama/Meta-Llama-3.1-8B-Instruct", pattern=MODEL_NAME_PATTERN)


def cors_allowed_origins() -> list[str]:
    configured = os.getenv("DALTP_CORS_ORIGINS") or ""
    origins = [origin.strip() for origin in configured.split(",") if origin.strip()]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]


app = FastAPI(title="DALTP API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    # Uploads arrive as base64 JSON, so cap the body before FastAPI reads it.
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_REQUEST_MB * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={"detail": f"That upload is too large. The limit is {MAX_REQUEST_MB} MB per request."},
        )
    return await call_next(request)


class SlidingWindowLimiter:
    """Small in-memory rate limiter (per process) for sign-up and sign-in."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        self.limit = limit
        self.window = window_seconds
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            bucket = self.hits[key]
            while bucket and now - bucket[0] > self.window:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False
            bucket.append(now)
            if len(self.hits) > 10_000:
                for stale_key in [k for k, v in self.hits.items() if not v]:
                    self.hits.pop(stale_key, None)
            return True


REGISTER_LIMITER = SlidingWindowLimiter(limit=env_int("DALTP_REGISTER_LIMIT", 5), window_seconds=3600)
LOGIN_IP_LIMITER = SlidingWindowLimiter(limit=env_int("DALTP_LOGIN_IP_LIMIT", 30), window_seconds=900)
LOGIN_EMAIL_LIMITER = SlidingWindowLimiter(limit=env_int("DALTP_LOGIN_EMAIL_LIMIT", 10), window_seconds=900)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for") or ""
    first = forwarded.split(",")[0].strip()
    return first or (request.client.host if request.client else "unknown")


def request_openrouter_key(x_openrouter_key: str | None = Header(default=None, alias=credentials.HEADER_NAME)) -> str | None:
    """The visitor's OpenRouter key from the X-OpenRouter-Key header, if sent.

    The key is only passed along in memory for this request (and the job it
    starts); it is never stored.
    """
    if x_openrouter_key is None or not x_openrouter_key.strip():
        return None
    key = credentials.normalize_key(x_openrouter_key)
    if not key:
        raise HTTPException(status_code=400, detail="That doesn't look like an OpenRouter key. OpenRouter keys start with sk-or-.")
    return key


def require_ai_key(api_key: str | None) -> None:
    if api_key:
        return
    with credentials.use_openrouter_key(None):
        if credentials.openrouter_key():
            return
    raise HTTPException(status_code=400, detail=str(credentials.MissingOpenRouterKey()))


def current_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def bertscore_backend_setting() -> str:
    backend = (os.getenv("DALTP_BERTSCORE_BACKEND") or "local").strip().lower()
    return backend if backend in {"local", "modal", "off"} else "local"


def bertscore_worker_configured() -> bool:
    return bool(
        os.getenv("DALTP_BERTSCORE_MODAL_URL")
        and os.getenv("DALTP_MODAL_PROXY_TOKEN_ID")
        and os.getenv("DALTP_MODAL_PROXY_TOKEN_SECRET")
    )


def estimate_bertscore_usd(pair_count: int) -> float:
    return (BERTSCORE_FIXED_SECONDS + BERTSCORE_SECONDS_PER_PAIR * pair_count) * MODAL_USD_PER_SECOND


def plan_bertscore(pair_count: int) -> tuple[str, float]:
    """Pick the BERTScore backend for one scoring run and reserve its budget.

    Returns (backend, reserved_usd). When the monthly Modal budget can't take
    this run, or the budget can't be checked, BERTScore is paused for the run
    (fail closed) and the other metrics are still scored.
    """
    backend = bertscore_backend_setting()
    if backend != "modal":
        return backend, 0.0
    if not bertscore_worker_configured():
        return "off", 0.0
    estimate = estimate_bertscore_usd(pair_count)
    try:
        reserved = db_store.reserve_usage(current_period(), BERTSCORE_METER, estimate, BERTSCORE_MONTHLY_CAP_USD)
    except Exception:
        return "paused", 0.0
    return ("modal", estimate) if reserved else ("paused", 0.0)


def settle_bertscore(reserved_usd: float, usage: dict[str, Any] | None) -> None:
    """Swap the reservation for the measured cost once scoring is done."""
    if reserved_usd <= 0 or not isinstance(usage, dict) or not usage.get("calls"):
        return  # nothing measured: keep the reservation (errs on the safe side)
    wall_seconds = float(usage.get("wall_seconds") or 0.0)
    actual = (wall_seconds + MODAL_IDLE_SECONDS * int(usage["calls"])) * MODAL_USD_PER_SECOND
    if wall_seconds <= 0:
        return
    try:
        db_store.adjust_usage(current_period(), BERTSCORE_METER, actual - reserved_usd)
    except Exception:
        pass


def bertscore_status_payload() -> dict[str, Any]:
    backend = bertscore_backend_setting()
    payload: dict[str, Any] = {"backend": backend, "status": "available"}
    if backend == "off":
        payload["status"] = "off"
    elif backend == "modal":
        if not bertscore_worker_configured():
            payload["status"] = "off"
        else:
            try:
                spent = db_store.get_usage(current_period(), BERTSCORE_METER)
                payload["status"] = "available" if spent + estimate_bertscore_usd(20) <= BERTSCORE_MONTHLY_CAP_USD else "paused"
            except Exception:
                payload["status"] = "paused"
    return payload


def scoped_collection_key(user: dict[str, Any], name: str) -> str:
    """The pgvector collection a user's corpus is stored under.

    Prefixed with a hash of the account id, so one account can never read or
    overwrite another account's vectors, whatever name it picks.
    """
    return f"{collection_prefix(user)}{slugify(name)}"[:160]


def collection_prefix(user: dict[str, Any]) -> str:
    owner = hashlib.sha256(str(user["id"]).encode("utf-8")).hexdigest()[:12]
    return f"u{owner}--"


def dataset_collection_key(dataset: dict[str, Any] | None) -> str | None:
    vector_store = (dataset or {}).get("vectorStore") or {}
    # Older datasets (before per-account keys) only recorded collectionName.
    return vector_store.get("collectionKey") or vector_store.get("collectionName")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def openrouter_problem(message: str) -> str | None:
    """A plain explanation for OpenRouter auth and credit errors, if it is one."""
    lowered = message.lower()
    if "add your openrouter key" in lowered:
        return str(credentials.MissingOpenRouterKey())
    if "402" in lowered or "insufficient credits" in lowered or "more credits" in lowered:
        return "Your OpenRouter key is out of credit. Add credit at openrouter.ai, or use a different key, then try again."
    if "401" in lowered or "403" in lowered or "invalid api key" in lowered or "no auth credentials" in lowered or "user not found" in lowered:
        return "OpenRouter refused your key. Check it under Settings, OpenRouter key, then try again."
    if "429" in lowered or "rate limit" in lowered:
        return "OpenRouter is rate-limiting your key right now. Wait a little and try again, or use a smaller dataset."
    return None


def clarify_generation_error(exc: Exception, api_base: str, kind: str) -> str:
    message = credentials.redact(str(exc))
    problem = openrouter_problem(message)
    if problem:
        return problem
    if "404" in message and "Not Found" in message:
        return f"{kind.upper()} generation could not reach the AI generation service. Please try again in a few minutes."
    if "Connection error" in message or "actively refused it" in message or "ConnectError" in message:
        return f"{kind.upper()} generation could not complete because the AI generation service was unavailable. Please try again later."
    return message


def normalize_relative_path(value: str | None, fallback: str) -> Path:
    raw = (value or fallback or "dataset.txt").replace("\\", "/").strip("/")
    candidate = Path(raw)
    safe_parts = [part for part in candidate.parts if part not in ("", ".", "..")]
    return Path(*safe_parts) if safe_parts else Path(fallback)


def slugify(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value.strip())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "daltp-run"


def training_output_dir_for_execution(run_name: str) -> str:
    run_slug = slugify(run_name)
    return f"/content/daltp_outputs/{run_slug}"


def default_evaluation_openrouter_model() -> str:
    return os.getenv("OPENROUTER_MODEL") or DEFAULT_EVALUATION_OPENROUTER_MODEL


def default_evaluation_openrouter_api_base() -> str:
    return os.getenv("OPENROUTER_API_BASE") or DEFAULT_GENERATION_API_BASE


def modal_evaluation_endpoint() -> str:
    return os.getenv("MODAL_EVAL_ENDPOINT") or ""


def openrouter_eval_api_key_configured() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def remove_tree_if_exists(path: Path) -> None:
    if path.exists() and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def upload_bytes(upload: DatasetUploadFile) -> bytes:
    if upload.encoding == "base64":
        return base64.b64decode(upload.content.encode("utf-8"))
    return upload.content.encode("utf-8")


def upload_text(upload: DatasetUploadFile) -> str:
    return upload_bytes(upload).decode("utf-8", errors="ignore")


def validate_uploaded_dataset_files(files: list[DatasetUploadFile]) -> None:
    unsupported_files: list[str] = []
    likely_source_docs: list[str] = []

    for index, upload in enumerate(files):
        file_name = upload.name or f"dataset-{index}.txt"
        relative_path = normalize_relative_path(upload.relativePath, file_name)
        suffix = Path(file_name).suffix.lower()
        mime_type = (upload.mimeType or "").lower()
        payload_bytes = upload_bytes(upload)

        if suffix not in UPLOADED_DATASET_EXTENSIONS:
            unsupported_files.append(relative_path.as_posix())
            continue

        # Guard against raw PDFs or other binary docs slipping through folder uploads.
        if mime_type == "application/pdf" or payload_bytes.startswith(b"%PDF"):
            likely_source_docs.append(relative_path.as_posix())

    if likely_source_docs or unsupported_files:
        rejected = likely_source_docs + unsupported_files
        raise HTTPException(
            status_code=400,
            detail=(
                "Upload dataset only accepts prepared dataset files (.json, .jsonl, .csv, .txt). "
                "Raw source documents like PDFs should go through 'Generate from documents' instead. "
                f"Rejected files: {', '.join(rejected[:8])}"
            ),
        )


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def file_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 2)


def adapter_size_mb() -> float:
    adapter_dir = BACKEND_DIR / "training" / "outputs" / "llama3_8b_sft"
    if not adapter_dir.exists():
        return 0.0
    total = 0
    for item in adapter_dir.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return round(total / (1024 * 1024), 2)


def default_training_config() -> dict[str, Any]:
    payload = load_json(TRAINING_CONFIG_PATH, {})
    return payload if isinstance(payload, dict) else {}


def built_in_datasets() -> list[dict[str, Any]]:
    return []


def list_uploaded_datasets(user_id: str) -> list[dict[str, Any]]:
    datasets = db_store.list_datasets(user_id)
    for dataset in datasets:
        if dataset.get("lineCount") is not None and dataset.get("sizeMb") is not None:
            continue
        payload = dataset_storage.download_dataset_artifact_bytes(dataset)
        text = payload.decode("utf-8", errors="ignore")
        dataset["lineCount"] = sum(1 for line in text.splitlines() if line.strip())
        dataset["sizeMb"] = round(len(payload) / (1024 * 1024), 2)
        db_store.upsert_dataset(dataset)
    return datasets


def dataset_catalog(user: dict[str, Any]) -> list[dict[str, Any]]:
    return built_in_datasets() + list_uploaded_datasets(user["id"])


def dataset_by_id(dataset_id: str, user: dict[str, Any]) -> dict[str, Any]:
    for dataset in dataset_catalog(user):
        if dataset["id"] == dataset_id:
            return dataset
    raise HTTPException(status_code=404, detail="Dataset not found for this account.")


def normalized_name(value: str) -> str:
    return " ".join(part for part in str(value or "").strip().lower().split())


def dataset_name_exists(user: dict[str, Any], dataset_name: str) -> bool:
    target = normalized_name(dataset_name)
    return any(normalized_name(dataset.get("name", "")) == target for dataset in dataset_catalog(user))


def bundle_run_name_exists(user_id: str, run_name: str) -> bool:
    target = normalized_name(run_name)
    return any(normalized_name(bundle.get("runName", "")) == target for bundle in list_bundles(user_id))


def evaluation_run_name_exists(user_id: str, run_name: str) -> bool:
    target = normalized_name(run_name)
    return any(
        normalized_name(load_run_manifest(run).get("runName", run.get("runName", ""))) == target
        for run in list_runs_for_user(user_id)
    )


def default_collection_name(dataset_name: str, user: dict[str, Any]) -> str:
    return f"{slugify(user['name'])}-{slugify(dataset_name)}"


def write_dataset_manifest(dataset_dir: Path, manifest: dict[str, Any]) -> None:
    write_json(dataset_dir / "manifest.json", manifest)


def ingest_dataset_source_to_vector_store(
    *,
    dataset_dir: Path,
    dataset_name: str,
    user: dict[str, Any],
    collection_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    source_root = dataset_dir / "source_files"
    if not source_root.exists():
        raise HTTPException(status_code=400, detail="Source documents are missing for this dataset.")

    collection_key = scoped_collection_key(user, collection_name)
    try:
        ingest_summary = data_ingestion.ingest_documents(
            input_path=str(source_root),
            collection_name=collection_key,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception as exc:
        message = credentials.redact(str(exc))
        problem = openrouter_problem(message)
        if problem is None and "chunks, more than the limit" in message:
            problem = message
        raise HTTPException(
            status_code=400,
            detail=problem
            or "DALTP could not prepare this corpus dataset for RAG search. Please make sure it contains readable text and try again.",
        ) from exc

    return {
        "ingested": True,
        "collectionName": collection_name,
        "collectionKey": collection_key,
        "chunkSize": chunk_size,
        "chunkOverlap": chunk_overlap,
        "documentsProcessed": ingest_summary.get("documents_processed", 0),
        "chunksCreated": ingest_summary.get("chunks_created", 0),
        "ingestedAt": now_iso(),
        "ingestedBy": user["id"],
        "datasetName": dataset_name,
        "backend": "pgvector",
    }


def delete_uploaded_dataset(dataset_id: str, user: dict[str, Any]) -> None:
    dataset = db_store.get_dataset(dataset_id, user["id"])
    if not dataset:
        raise HTTPException(status_code=404, detail="Uploaded dataset not found for this account.")

    dataset_storage.delete_dataset_artifact(dataset)
    collection_key = ((dataset.get("vectorStore") or {}).get("collectionKey")) or ""
    if collection_key.startswith(collection_prefix(user)):
        try:
            embed_db.delete_collection(collection_key)
        except Exception:
            pass  # the dataset is still removed; stray vectors are harmless to other accounts
    db_store.delete_dataset(dataset_id, user["id"])


def delete_run_bundle(bundle_id: str, user: dict[str, Any]) -> None:
    bundle_row = db_store.get_bundle(bundle_id, user["id"])
    if not bundle_row:
        raise HTTPException(status_code=404, detail="Run bundle not found for this account.")

    if bundle_row.get("storageProvider") == "supabase":
        bundle_storage.delete_bundle_archive(bundle_row)
    db_store.delete_bundle(bundle_id, user["id"])


def delete_model_artifact(model_id: str, user: dict[str, Any]) -> None:
    model = db_store.get_model(model_id, user["id"])
    if not model:
        raise HTTPException(status_code=404, detail="Model artifact not found for this account.")

    if (model.get("storageProvider") or "azure_blob") == "azure_blob":
        model_storage.delete_model_archive(model)
    db_store.delete_model(model_id, user["id"])


def write_model_manifest(model_dir: Path, manifest: dict[str, Any]) -> None:
    write_json(model_dir / "manifest.json", manifest)


def list_model_artifacts(user_id: str) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for model in db_store.list_models(user_id):
        archive_size_mb = model.get("archiveSizeMb")
        if archive_size_mb is None:
            total_size = sum(int(file.get("size") or 0) for file in model.get("files", []))
            archive_size_mb = round(total_size / (1024 * 1024), 2)
        artifacts.append(
            {
                "id": model["id"],
                "name": model["name"],
                "source": model["source"],
                "baseModel": model.get("baseModel"),
                "peftMethod": model.get("peftMethod", "qlora"),
                "loraRank": model.get("loraRank"),
                "runName": model.get("runName"),
                "storageProvider": model.get("storageProvider", "azure_blob"),
                "storageBucket": model.get("storageBucket", ""),
                "archivePath": model.get("archivePath"),
                "ownerId": user_id,
                "createdAt": model.get("createdAt", now_iso()),
                "fileCount": len(model.get("files", [])),
                "archiveSizeMb": archive_size_mb,
                "downloadUrl": f"/api/models/{model['id']}/download",
            }
        )
    return artifacts


def model_artifact_by_id(model_id: str, user_id: str) -> dict[str, Any]:
    model = db_store.get_model(model_id, user_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model artifact not found for this account.")
    archive_size_mb = model.get("archiveSizeMb")
    if archive_size_mb is None:
        total_size = sum(int(file.get("size") or 0) for file in model.get("files", []))
        archive_size_mb = round(total_size / (1024 * 1024), 2)
    artifact = {
        "id": model["id"],
        "name": model["name"],
        "source": model["source"],
        "baseModel": model.get("baseModel"),
        "peftMethod": model.get("peftMethod", "qlora"),
        "loraRank": model.get("loraRank"),
        "runName": model.get("runName"),
        "storageProvider": model.get("storageProvider", "azure_blob"),
        "storageBucket": model.get("storageBucket", ""),
        "archivePath": model.get("archivePath"),
        "modelDir": model.get("modelDir"),
        "ownerId": user_id,
        "createdAt": model.get("createdAt", now_iso()),
        "fileCount": len(model.get("files", [])),
        "downloadUrl": f"/api/models/{model_id}/download",
        "archiveSizeMb": archive_size_mb,
    }
    return artifact


def model_artifact_name_exists(user_id: str, model_name: str) -> bool:
    target = normalized_name(model_name)
    return any(normalized_name(model.get("name", "")) == target for model in list_model_artifacts(user_id))


def build_directory_archive(source_dir: Path, archive_path: Path) -> None:
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_path in source_dir.rglob("*"):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(source_dir))


def persist_evaluation_run_artifact(
    *,
    run_id: str,
    user: dict[str, Any],
    run_name: str,
    run_dir: Path,
    manifest: dict[str, Any],
    summary: dict[str, Any] | None,
    created_at: str,
) -> dict[str, Any]:
    evaluation_storage.require_supabase_evaluation_storage()
    archive_path = run_dir.with_suffix(".zip")
    build_directory_archive(run_dir, archive_path)
    storage_metadata = evaluation_storage.upload_evaluation_archive(
        archive_path,
        user_id=user["id"],
        run_id=run_id,
    )
    db_store.upsert_eval_run(
        run_id=run_id,
        owner_id=user["id"],
        run_name=run_name,
        created_at=created_at,
        updated_at=now_iso(),
        created_by=user["email"],
        run_dir="",
        storage_provider=storage_metadata["storageProvider"],
        storage_bucket=storage_metadata["storageBucket"],
        archive_path=storage_metadata["archivePath"],
        manifest=manifest,
        summary=summary,
    )
    archive_path.unlink(missing_ok=True)
    remove_tree_if_exists(run_dir)
    return storage_metadata


def create_model_import_workspace(
    *,
    user: dict[str, Any],
    model_name: str,
    base_model: str,
    peft_method: str,
    lora_rank: int | None,
) -> tuple[str, Path, Path, dict[str, Any]]:
    model_name = model_name.strip()
    if model_artifact_name_exists(user["id"], model_name):
        raise HTTPException(status_code=400, detail=f"A model artifact named '{model_name}' already exists in this account.")

    artifact_id = f"model-{slugify(model_name)}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    model_dir = Path(tempfile.mkdtemp(prefix=f"daltp_models_{user['id']}_")) / artifact_id
    model_dir.mkdir(parents=True, exist_ok=True)
    files_dir = model_dir / "artifact_files"
    files_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "id": artifact_id,
        "name": model_name,
        "source": "imported",
        "baseModel": base_model.strip(),
        "peftMethod": peft_method,
        "loraRank": lora_rank,
        "ownerId": user["id"],
        "createdAt": now_iso(),
        "runName": None,
    }
    return artifact_id, model_dir, files_dir, manifest


def finalize_model_import(model_dir: Path, manifest: dict[str, Any], saved_files: list[dict[str, Any]], user_id: str) -> dict[str, Any]:
    manifest["files"] = saved_files
    write_model_manifest(model_dir, manifest)
    archive_path = model_dir.with_suffix(".zip")
    build_directory_archive(model_dir / "artifact_files", archive_path)
    storage_metadata = model_storage.upload_model_archive(
        archive_path,
        user_id=user_id,
        model_id=manifest["id"],
    )
    archive_size_mb = round(archive_path.stat().st_size / (1024 * 1024), 2)
    db_store.upsert_model(
        {
            **manifest,
            "storageProvider": storage_metadata["storageProvider"],
            "storageBucket": storage_metadata["storageBucket"],
            "modelDir": "",
            "archivePath": storage_metadata["archivePath"],
            "archiveSizeMb": archive_size_mb,
        }
    )
    archive_path.unlink(missing_ok=True)
    remove_tree_if_exists(model_dir.parent)
    artifact = model_artifact_by_id(manifest["id"], user_id)
    return artifact


def extract_zip_to_model_files(archive_source: Any, files_dir: Path) -> list[dict[str, Any]]:
    saved_files: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(archive_source) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                relative_path = normalize_relative_path(member.filename, f"artifact-{len(saved_files)}")
                target_path = files_dir / relative_path
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(archive.read(member))
                saved_files.append(
                    {
                        "name": Path(relative_path).name,
                        "relativePath": relative_path.as_posix(),
                        "size": member.file_size,
                        "mimeType": None,
                    }
                )
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="Uploaded model archive is not a valid zip file.") from exc
    return saved_files


def import_model_artifact(payload: ModelImportPayload, user: dict[str, Any]) -> dict[str, Any]:
    model_name = payload.name.strip()
    artifact_id, model_dir, files_dir, manifest = create_model_import_workspace(
        user=user,
        model_name=model_name,
        base_model=payload.baseModel,
        peft_method=payload.peftMethod,
        lora_rank=payload.loraRank,
    )

    saved_files: list[dict[str, Any]] = []
    if len(payload.files) == 1 and Path(payload.files[0].name or "").suffix.lower() == ".zip":
        archive_upload = payload.files[0]
        archive_bytes = upload_bytes(archive_upload)
        saved_files = extract_zip_to_model_files(io.BytesIO(archive_bytes), files_dir)
    else:
        for index, upload in enumerate(payload.files):
            file_name = upload.name or f"artifact-{index}"
            relative_path = normalize_relative_path(upload.relativePath, file_name)
            target_path = files_dir / relative_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            file_bytes = upload_bytes(upload)
            target_path.write_bytes(file_bytes)
            saved_files.append(
                {
                    "name": file_name,
                    "relativePath": relative_path.as_posix(),
                    "size": upload.size or len(file_bytes),
                    "mimeType": upload.mimeType,
                }
            )

    return finalize_model_import(model_dir, manifest, saved_files, user["id"])


async def import_model_archive_upload(
    *,
    name: str,
    base_model: str,
    peft_method: str,
    lora_rank: int | None,
    archive: UploadFile,
    user: dict[str, Any],
) -> dict[str, Any]:
    artifact_id, model_dir, files_dir, manifest = create_model_import_workspace(
        user=user,
        model_name=name,
        base_model=base_model,
        peft_method=peft_method,
        lora_rank=lora_rank,
    )
    saved_files = extract_zip_to_model_files(archive.file, files_dir)
    return finalize_model_import(model_dir, manifest, saved_files, user["id"])


def list_jobs(user_id: str) -> list[dict[str, Any]]:
    return [job_for_client(job) for job in db_store.list_jobs(user_id)]


def sanitize_job_log_for_display(text: str) -> str:
    sanitized = str(text or "")
    if not sanitized:
        return ""

    # Job logs are useful, but the UI should not expose machine-local paths,
    # signed URL query strings, or token-shaped secrets.
    sanitized = re.sub(r"[A-Za-z]:\\[^\s\"']+", "[local path]", sanitized)
    sanitized = re.sub(r"(?<!:)//[^\s\"']+", "//[redacted]", sanitized)
    sanitized = credentials.redact(sanitized)
    sanitized = re.sub(r"\b(?:hf|sk|rk)[_-][A-Za-z0-9_-]{12,}", "[redacted token]", sanitized)
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9._-]+", "Bearer [redacted]", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"(https?://[^\s\"'?]+)\?[^\s\"']+", r"\1?[redacted]", sanitized)

    cleaned_lines = []
    hidden_technical_details = False
    technical_prefixes = (
        "Traceback ",
        "File ",
        "RuntimeError:",
        "OverflowError:",
        "ValueError:",
        "HTTPError:",
        "raise ",
        "with ",
        "return ",
    )
    for line in sanitized.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith(technical_prefixes)
            or "run_logged_command(" in stripped
            or stripped.startswith("~")
            or stripped.startswith("^")
        ):
            hidden_technical_details = True
            continue
        cleaned_lines.append(line)

    if hidden_technical_details:
        cleaned_lines.append("Technical details were hidden for safety.")
    return "\n".join(cleaned_lines).strip()


def job_for_client(job: dict[str, Any]) -> dict[str, Any]:
    return {
        **job,
        "logs": sanitize_job_log_for_display(job.get("logs", "")),
        "logPath": "",
        "jobDir": "",
    }


def job_handle(job_id: str, owner_id: str) -> dict[str, str]:
    return {"id": job_id, "ownerId": owner_id}


def job_id_from_ref(job_ref: dict[str, str] | str) -> str:
    return job_ref["id"] if isinstance(job_ref, dict) else str(job_ref)


def append_job_log(job_ref: dict[str, str], text: str) -> None:
    # Redact before writing: tracebacks and provider errors must never put a
    # visitor's key into the database.
    db_store.append_job_log(job_ref["id"], job_ref["ownerId"], credentials.redact(text), now_iso())


def read_job_log(job_ref: dict[str, str], max_lines: int = 120) -> str:
    job = db_store.get_job(job_ref["id"], job_ref["ownerId"])
    if not job:
        return ""
    lines = str(job.get("logs") or "").splitlines()
    return "\n".join(lines[-max_lines:])


def update_job_manifest(job_ref: dict[str, str], **changes: Any) -> dict[str, Any]:
    manifest = db_store.get_job(job_ref["id"], job_ref["ownerId"])
    if not manifest:
        raise RuntimeError(f"Job {job_ref['id']} no longer exists.")
    if isinstance(changes.get("error"), str):
        changes["error"] = credentials.redact(changes["error"])
    manifest.update(changes)
    manifest["updatedAt"] = now_iso()
    db_store.upsert_job(manifest)
    return manifest


def ensure_no_unfinished_job(user: dict[str, Any]) -> None:
    if db_store.count_unfinished_jobs(user["id"]) > 0:
        raise HTTPException(
            status_code=409,
            detail="You already have a job queued or running. Wait for it to finish, then start the next one.",
        )


def create_job(user: dict[str, Any], job_type: str, title: str, metadata: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    ensure_no_unfinished_job(user)
    job_id = f"{job_type}-{datetime.now().strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(4)}"
    manifest = {
        "id": job_id,
        "type": job_type,
        "title": title,
        "status": "queued",
        "ownerId": user["id"],
        "createdAt": now_iso(),
        "updatedAt": now_iso(),
        "metadata": metadata or {},
        "logs": "",
        "logPath": f"postgres://daltp_jobs/{job_id}/logs",
        "jobDir": f"postgres://daltp_jobs/{job_id}",
    }
    db_store.upsert_job(manifest)
    return manifest, job_handle(job_id, user["id"])


def get_job_manifest(job_id: str, user: dict[str, Any]) -> dict[str, Any]:
    manifest = db_store.get_job(job_id, user["id"])
    if not manifest:
        raise HTTPException(status_code=404, detail="Job not found for this account.")
    return manifest


def delete_job_record(job_id: str, user: dict[str, Any]) -> None:
    manifest = db_store.get_job(job_id, user["id"])
    if not manifest:
        raise HTTPException(status_code=404, detail="Job not found for this account.")
    if manifest.get("status") in {"queued", "running"}:
        raise HTTPException(status_code=400, detail="Running jobs cannot be removed yet.")
    db_store.delete_job(job_id, user["id"])


def start_background_job(job_ref: dict[str, str], runner, api_key: str | None = None) -> None:
    """Run a job in a background thread.

    The visitor's key (if any) is set in that thread's context only. At most
    MAX_CONCURRENT_JOBS jobs run at once (the free host has 512 MB); the rest
    wait as "queued".
    """

    def run() -> None:
        with credentials.use_openrouter_key(api_key):
            with JOB_SLOTS:
                runner(job_ref)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()


def run_logged_command(command: list[str], *, cwd: Path, path: dict[str, str], step_label: str) -> None:
    # The key goes to the child through its environment (never argv), and only
    # when this job has one.
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=credentials.child_env(),
    )
    if process.stdout is not None:
        for line in process.stdout:
            cleaned_line = line.strip()
            progress_prefixes = (
                "Generated ",
                "Scoring ",
                "Running BERTScore",
                "Finished BERTScore",
                "BERTScore ",
                "Wrote ",
            )
            if cleaned_line.startswith(progress_prefixes) or "Error" in cleaned_line:
                append_job_log(path, line)
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{step_label} failed with exit code {return_code}.")


def sanitize_user_visible_error(text: str) -> str:
    sanitized = str(text or "").strip()
    if not sanitized:
        return "The operation failed."

    # Avoid surfacing machine-specific filesystem details directly in user-facing copy.
    sanitized = re.sub(r"[A-Za-z]:\\[^\s\"]+", "[local path]", sanitized)
    sanitized = re.sub(r"/(?:[^/\s]+/)+[^/\s]+", "[local path]", sanitized)

    # Avoid accidentally surfacing token-looking strings.
    sanitized = credentials.redact(sanitized)
    sanitized = re.sub(r"\b(?:hf|sk|rk)[_-][A-Za-z0-9_-]{12,}", "[redacted token]", sanitized)
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9._-]+", "Bearer [redacted]", sanitized, flags=re.IGNORECASE)

    return " ".join(sanitized.split())


def summarize_evaluation_failure(exc: Exception, job_path: dict[str, str]) -> str:
    raw_message = str(exc)
    log_excerpt = read_job_log(job_path, max_lines=80)
    combined = f"{raw_message}\n{log_excerpt}".lower()

    if "modal evaluation endpoint" in combined or "could not reach the modal evaluation endpoint" in combined:
        return (
            "DALTP could not reach the service that runs fine-tuned model predictions. "
            "Please try again in a few minutes. If this keeps happening, the fine-tuned model service may need to be reconnected."
        )

    if "modal response" in combined:
        return (
            "The fine-tuned model service returned an answer DALTP could not read. "
            "Please try again. If it happens again, re-import the model artifact before running evaluation."
        )

    provider_markers = ("openrouter", "error code:", "authenticationerror", "ratelimiterror", "permissiondeniederror", "apistatuserror")
    if any(marker in combined for marker in provider_markers):
        problem = openrouter_problem(combined)
        if problem:
            return problem

    if "colab predictions" in combined:
        return sanitize_user_visible_error(raw_message)

    if "gated repo" in combined or ("401" in combined and "huggingface" in combined) or "repositorynotfounderror" in combined:
        return (
            "DALTP could not load the base model needed for fine-tuned evaluation. "
            "Please ask the workspace owner to confirm that the model is available to this workspace."
        )

    if "not a valid model identifier" in combined or "could not find" in combined and "hugging face" in combined:
        return (
            "DALTP could not find the base model linked to this model artifact. "
            "Please re-import the model artifact with the correct base model selected."
        )

    if "cuda out of memory" in combined or "outofmemoryerror" in combined or "not enough memory" in combined:
        return (
            "Evaluation ran out of memory while running the selected model. "
            "Try fewer model types, use a smaller benchmark dataset, or try again later."
        )

    if "bitsandbytes" in combined or "4-bit" in combined:
        if "cuda" in combined or "gpu" in combined or "compiled without gpu support" in combined:
            return (
                "DALTP could not start the fine-tuned model in 4-bit mode. "
                "Please try again later or re-import the model artifact."
            )

    if "adapter" in combined and ("does not exist" in combined or "not found" in combined):
        return (
            "DALTP could not load the selected fine-tuned model files. "
            "Please re-import that model artifact and run evaluation again."
        )

    if "benchmark generation failed" in combined or "held-out benchmark" in combined:
        return (
            "DALTP could not create a benchmark from the selected corpus dataset. "
            "Please choose a corpus dataset with enough readable text, or use an existing benchmark dataset."
        )

    if "prediction generation (base)" in combined:
        return (
            "DALTP could not finish generating answers for the base model. "
            "Please try again later, or run evaluation with fewer benchmark samples."
        )

    if "prediction generation (rag)" in combined:
        return (
            "DALTP could not finish generating answers for the RAG model. "
            "Please make sure the selected corpus dataset has been ingested for search, then try again."
        )

    if "prediction generation (fine_tuned" in combined:
        return (
            "DALTP could not finish generating answers for the fine-tuned model. "
            "Please re-check the selected model artifact, then try again."
        )

    if "overflowerror" in combined or "too large to score" in combined:
        return (
            "DALTP generated the model answers, but one or more benchmark answers or predictions were too large to score. "
            "Please try again with a smaller benchmark dataset or shorter benchmark answers."
        )

    if "evaluation scoring failed" in combined:
        return (
            "DALTP generated the model answers but could not calculate the final scores. "
            "Please try again with a smaller benchmark dataset. If it still fails, one or more benchmark answers may be missing or too large to score."
        )

    return sanitize_user_visible_error(raw_message)


def load_users() -> list[dict[str, Any]]:
    return []


def save_users(users: list[dict[str, Any]]) -> None:
    return None


def load_sessions() -> dict[str, dict[str, Any]]:
    return {}


def save_sessions(sessions: dict[str, dict[str, Any]]) -> None:
    return None


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt_value = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_value.encode("utf-8"), 120_000)
    return base64.b64encode(digest).decode("utf-8"), salt_value


def verify_password(password: str, password_hash: str, password_salt: str) -> bool:
    candidate_hash, _ = hash_password(password, password_salt)
    return secrets.compare_digest(candidate_hash, password_hash)


def create_session_token(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    created_at = now_iso()
    db_store.create_session(token, user_id, created_at, created_at)
    return token


def workspace_summary_for_user(user: dict[str, Any]) -> dict[str, Any]:
    uploaded = list_uploaded_datasets(user["id"])
    bundles = list_bundles(user["id"])
    models = sorted({bundle["baseModel"] for bundle in bundles if bundle.get("baseModel")})
    return {
        "uploadedDatasetCount": len(uploaded),
        "bundleCount": len(bundles),
        "recentModels": models[:4],
    }


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")

    token = authorization.split(" ", 1)[1].strip()
    session = db_store.get_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Session is invalid or expired.")
    try:
        last_seen = datetime.fromisoformat(str(session.get("lastSeenAt")))
        if last_seen.tzinfo is None:
            last_seen = last_seen.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - last_seen > timedelta(days=SESSION_IDLE_DAYS):
            db_store.delete_session(token)
            raise HTTPException(status_code=401, detail="Session is invalid or expired.")
    except (TypeError, ValueError):
        pass

    user = db_store.get_user_by_id(session["userId"])
    if not user:
        db_store.delete_session(token)
        raise HTTPException(status_code=401, detail="User account no longer exists.")

    db_store.touch_session(token, now_iso())
    return user


def load_run_manifest(run: dict[str, Any]) -> dict[str, Any]:
    payload = run.get("manifest") or {}
    return payload if isinstance(payload, dict) else {}


def run_record_for_user(run_id: str, user_id: str) -> dict[str, Any]:
    run_entry = db_store.get_eval_run(run_id, user_id)
    if not run_entry:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_entry


def is_supabase_evaluation_run(run: dict[str, Any]) -> bool:
    return run.get("storageProvider") == "supabase" and bool(run.get("storageBucket")) and bool(run.get("archivePath"))


def list_runs_for_user(user_id: str) -> list[dict[str, Any]]:
    return [run for run in db_store.list_eval_runs(user_id) if is_supabase_evaluation_run(run)]


def summary_from_run(run: dict[str, Any]) -> dict[str, Any]:
    summary_json = run.get("summary") or {}
    manifest = load_run_manifest(run)
    systems = []
    for system_name, metrics in (summary_json.get("systems") or {}).items():
        systems.append(
            {
                "name": system_name,
                "label": system_name.replace("_", " "),
                "metrics": metrics,
            }
        )
    return {
        "runId": run["id"],
        "runName": manifest.get("runName", run["runName"]),
        "benchmarkSize": summary_json.get("benchmark_size", 0),
        "createdAt": run.get("createdAt"),
        "updatedAt": run.get("updatedAt"),
        "hasScoredOutputs": bool(systems),
        "systems": systems,
    }


def numeric_metric(metrics: dict[str, Any] | None, key: str, default: float = 0.0) -> float:
    value = (metrics or {}).get(key)
    return value if isinstance(value, (int, float)) else default


def ensure_scored_evaluation_run(run: dict[str, Any]) -> None:
    if not is_supabase_evaluation_run(run):
        raise HTTPException(status_code=404, detail="This evaluation report is not available for download yet.")
    if summary_from_run(run).get("hasScoredOutputs"):
        return
    raise HTTPException(status_code=404, detail="Evaluation report is not available until scoring completes successfully.")


def delete_evaluation_run(run_id: str, user: dict[str, Any]) -> None:
    run = run_record_for_user(run_id, user["id"])
    evaluation_storage.delete_evaluation_archive(run)
    db_store.delete_eval_run(run_id, user["id"])


def list_bundles(user_id: str) -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    for bundle in db_store.list_bundles(user_id):
        archive = Path(bundle["archivePath"] or "")
        bundles.append(
            {
                "id": bundle["id"],
                "runName": bundle["runName"],
                "executionMode": bundle["executionMode"],
                "baseModel": bundle.get("baseModel"),
                "peftMethod": bundle.get("peftMethod", "qlora"),
                "loraRank": bundle.get("loraRank", 16),
                "qaDatasetId": bundle.get("qaDatasetId"),
                "instructionDatasetId": bundle.get("instructionDatasetId"),
                "configMode": bundle.get("configMode"),
                "createdAt": bundle.get("createdAt", now_iso()),
                "archiveSizeMb": file_size_mb(archive) if archive.exists() else 0,
                "commands": bundle.get("commands", {"colab": []}),
                "downloadUrl": f"/api/run-bundles/{bundle['id']}/download",
            }
        )
    return bundles


def bundle_by_id(bundle_id: str, user_id: str) -> tuple[dict[str, Any], Path]:
    bundle_row = db_store.get_bundle(bundle_id, user_id)
    if not bundle_row:
        raise HTTPException(status_code=404, detail="Run bundle not found for this account.")
    bundle_dir_value = bundle_row.get("bundleDir") or ""
    bundle_dir = Path(bundle_dir_value) if bundle_dir_value else Path()
    bundle = {
        "id": bundle_row["id"],
        "runName": bundle_row["runName"],
        "executionMode": bundle_row["executionMode"],
        "baseModel": bundle_row.get("baseModel"),
        "peftMethod": bundle_row.get("peftMethod", "qlora"),
        "loraRank": bundle_row.get("loraRank", 16),
        "qaDatasetId": bundle_row.get("qaDatasetId"),
        "instructionDatasetId": bundle_row.get("instructionDatasetId"),
        "configMode": bundle_row.get("configMode"),
        "createdAt": bundle_row.get("createdAt", now_iso()),
        "commands": bundle_row.get("commands", {"colab": []}),
        "downloadUrl": f"/api/run-bundles/{bundle_id}/download",
        "storageProvider": bundle_row.get("storageProvider"),
        "storageBucket": bundle_row.get("storageBucket", ""),
        "archivePath": bundle_row.get("archivePath"),
        "archiveSizeMb": file_size_mb(bundle_dir.with_suffix(".zip")) if bundle_dir_value else 0,
    }
    return bundle, bundle_dir


def features_payload() -> dict[str, Any]:
    with credentials.use_openrouter_key(None):
        server_key = bool(credentials.openrouter_key())
    return {
        "serverOpenRouterKey": server_key,
        "evaluationModel": default_evaluation_openrouter_model(),
        "embeddingModel": embeddings_module.openrouter_embedding_model(),
        "fineTunedSources": ["colab", "modal"] if modal_evaluation_endpoint() else ["colab"],
        "modelImport": model_storage.is_azure_model_storage_enabled(),
        "bertscore": bertscore_status_payload(),
        "limits": {
            "maxBenchmarkSamples": MAX_BENCHMARK_SAMPLES,
            "maxRequestMb": MAX_REQUEST_MB,
            "maxDatasets": MAX_DATASETS_PER_USER,
        },
    }


def options_payload() -> dict[str, Any]:
    return {
        "models": [
            {
                "id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
                "name": "Llama 3.1 8B",
                "provider": "Meta",
                "params": "8B params",
                "vramHint": "16GB VRAM with QLoRA",
            },
        ],
        "peftMethods": [
            {"id": "qlora", "label": "QLoRA (4-bit)"},
            {"id": "lora", "label": "LoRA"},
        ],
        "loraRanks": [8, 16, 32],
        "configPresets": [
            {
                "id": "balanced-qlora",
                "label": "Balanced QLoRA",
                "description": "Default DALTP preset tuned for practical Colab runs.",
                "manualDefaults": {
                    "learningRate": 0.0001,
                    "epochs": 3,
                    "batchSize": 1,
                    "gradientAccumulationSteps": 8,
                    "maxLength": 2048,
                    "dtype": "bfloat16",
                    "loadIn4bit": True,
                },
            },
            {
                "id": "fast-iteration",
                "label": "Fast iteration",
                "description": "Shorter run for quick workflow validation.",
                "manualDefaults": {
                    "learningRate": 0.00015,
                    "epochs": 1,
                    "batchSize": 1,
                    "gradientAccumulationSteps": 4,
                    "maxLength": 1024,
                    "dtype": "bfloat16",
                    "loadIn4bit": True,
                },
            },
        ],
    }


def preset_by_id(preset_id: str | None) -> dict[str, Any] | None:
    for preset in options_payload()["configPresets"]:
        if preset["id"] == preset_id:
            return preset
    return None


def build_dashboard_payload(user: dict[str, Any]) -> dict[str, Any]:
    runs = list_runs_for_user(user["id"])
    scored_runs = []
    recent_runs = []
    best_bert = 0.0
    for run in runs:
        summary = summary_from_run(run)
        manifest = load_run_manifest(run)
        systems = summary["systems"]
        if not systems:
            continue
        scored_runs.append(run)
        best_system = max(systems, key=lambda system: numeric_metric(system.get("metrics"), "BERTScore F1"), default=None)
        if best_system:
            best_bert = max(best_bert, numeric_metric(best_system.get("metrics"), "BERTScore F1"))
        recent_runs.append(
            {
                "id": run["id"],
                "name": manifest.get("runName", run["runName"]),
                "model": "Llama 3.1 8B",
                "status": "Done" if systems else "Pending",
                "progress": 100 if systems else 0,
                "metric": f"{numeric_metric(best_system.get('metrics'), 'ROUGE-L'):.4f}" if best_system else "--",
                "metricLabel": f"best ROUGE-L ({best_system['name'].replace('_', ' ')})" if best_system else "awaiting scored outputs",
                "benchmarkSize": summary.get("benchmarkSize", 0),
                "updatedAt": run.get("updatedAt") or run.get("createdAt"),
            }
        )

    workspace = workspace_summary_for_user(user)
    return {
        "stats": [
            {"label": "Scored runs", "value": len(scored_runs), "subtext": "completed evaluation reports", "tone": "green"},
            {"label": "Best BERTScore F1", "value": f"{best_bert:.4f}" if best_bert else "0.0000", "subtext": "across scored runs", "tone": "green"},
            {"label": "My datasets", "value": len(dataset_catalog(user)), "subtext": f"{workspace['uploadedDatasetCount']} uploaded by you", "tone": "green"},
            {"label": "Prepared bundles", "value": workspace["bundleCount"], "subtext": "Colab launch packages", "tone": "amber"},
        ],
        "recentRuns": recent_runs[:6],
        "defaultRunId": recent_runs[0]["id"] if recent_runs else None,
        "adapterSizeMb": adapter_size_mb(),
        "datasetCount": len(dataset_catalog(user)),
        "workspace": workspace,
    }


def ensure_dataset_quota(user: dict[str, Any]) -> None:
    if len(list_uploaded_datasets(user["id"])) >= MAX_DATASETS_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=f"This account has reached its limit of {MAX_DATASETS_PER_USER} datasets. Delete one you no longer need, then try again.",
        )


def ensure_eval_run_quota(user: dict[str, Any]) -> None:
    if len(list_runs_for_user(user["id"])) >= MAX_EVAL_RUNS_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=f"This account has reached its limit of {MAX_EVAL_RUNS_PER_USER} evaluation reports. Remove one you no longer need, then try again.",
        )


def create_uploaded_dataset(payload: DatasetUploadPayload, user: dict[str, Any]) -> dict[str, Any]:
    dataset_storage.require_supabase_dataset_storage()
    dataset_name = payload.name.strip()
    if dataset_name_exists(user, dataset_name):
        raise HTTPException(status_code=400, detail=f"A dataset named '{dataset_name}' already exists in this account.")
    ensure_dataset_quota(user)
    validate_uploaded_dataset_files(payload.files)

    dataset_id = f"user-{slugify(dataset_name)}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="daltp_dataset_") as temp_dir:
        dataset_dir = Path(temp_dir) / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)

        saved_files = []
        combined_chunks: list[str] = []
        first_extension = ".txt"
        for index, upload in enumerate(payload.files):
            file_name = upload.name or f"{payload.kind}-{index}.txt"
            relative_path = normalize_relative_path(upload.relativePath, file_name)
            content = upload_text(upload).rstrip()
            if content:
                combined_chunks.append(content)
            saved_files.append(
                {
                    "name": file_name,
                    "relativePath": relative_path.as_posix(),
                    "size": upload.size or len(upload_bytes(upload)),
                    "mimeType": upload.mimeType,
                }
            )

            extension = Path(file_name).suffix.lower()
            if index == 0 and extension in {".jsonl", ".json", ".csv", ".txt"}:
                first_extension = extension

        stored_file_name = f"dataset{first_extension or '.txt'}"
        combined_path = dataset_dir / stored_file_name
        combined_payload = "\n".join(chunk for chunk in combined_chunks if chunk)
        if combined_payload and not combined_payload.endswith("\n"):
            combined_payload += "\n"
        combined_path.write_text(combined_payload, encoding="utf-8")

        manifest = {
            "id": dataset_id,
            "name": dataset_name,
            "kind": payload.kind,
            "description": f"User-uploaded {payload.kind} dataset.",
            "source": "uploaded",
            "ownerId": user["id"],
            "storedFileName": stored_file_name,
            "createdAt": now_iso(),
            "files": saved_files,
            "vectorStore": None,
        }
        combined_line_count = line_count(combined_path)
        combined_size_mb = file_size_mb(combined_path)
        storage_metadata = dataset_storage.upload_dataset_artifact(
            combined_path,
            user_id=user["id"],
            dataset_id=dataset_id,
            stored_file_name=stored_file_name,
            mime_type="text/plain",
        )
        manifest.update(storage_metadata)
    db_store.upsert_dataset(
        {
            **manifest,
            "path": storage_metadata["path"],
            "datasetDir": "",
            "lineCount": combined_line_count,
            "sizeMb": combined_size_mb,
            "generator": None,
        }
    )

    return {
        "id": dataset_id,
        "name": manifest["name"],
        "kind": payload.kind,
        "description": manifest["description"],
        "source": "uploaded",
        "ownerId": user["id"],
        "path": storage_metadata["path"],
        "lineCount": combined_line_count,
        "sizeMb": combined_size_mb,
        "createdAt": manifest["createdAt"],
        "files": saved_files,
        "vectorStore": manifest["vectorStore"],
        "storageProvider": manifest.get("storageProvider", "supabase"),
        "storageBucket": manifest.get("storageBucket", ""),
    }


def create_source_documents(files: list[DatasetUploadFile], target_dir: Path, fallback_prefix: str) -> list[dict[str, Any]]:
    source_dir = target_dir / "source_files"
    source_dir.mkdir(parents=True, exist_ok=True)
    saved_files = []

    for index, upload in enumerate(files):
        file_name = upload.name or f"{fallback_prefix}-{index}.txt"
        relative_path = normalize_relative_path(upload.relativePath, file_name)
        target_path = source_dir / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(upload_bytes(upload))
        saved_files.append(
            {
                "name": file_name,
                "relativePath": relative_path.as_posix(),
                "size": upload.size or len(upload_bytes(upload)),
                "mimeType": upload.mimeType,
            }
        )

    return saved_files


def create_generated_dataset(payload: DatasetGeneratePayload, user: dict[str, Any]) -> dict[str, Any]:
    dataset_storage.require_supabase_dataset_storage()
    if payload.kind == "benchmark":
        if not payload.corpusDatasetId:
            raise HTTPException(status_code=400, detail="Choose a corpus dataset before generating a benchmark dataset.")
        return create_benchmark_dataset_from_corpus(
            payload.corpusDatasetId,
            BenchmarkGenerationPayload(
                name=payload.name,
                qaGenerationModel=payload.modelName,
                qaApiBase=payload.apiBase,
                numPairs=payload.qaNumPairs,
                chunkSize=payload.qaChunkSize,
                chunkOverlap=payload.qaChunkOverlap,
                maxContextsPerDocument=payload.qaMaxContextsPerDocument,
            ),
            user,
        )

    dataset_name = payload.name.strip()
    if dataset_name_exists(user, dataset_name):
        raise HTTPException(status_code=400, detail=f"A dataset named '{dataset_name}' already exists in this account.")
    if not payload.files:
        raise HTTPException(status_code=400, detail="Choose source documents before generating a dataset.")

    owner_dir = Path(tempfile.mkdtemp(prefix=f"daltp_datasets_{user['id']}_"))
    dataset_id = f"user-{slugify(dataset_name)}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    dataset_dir = owner_dir / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)

    saved_files = create_source_documents(payload.files, dataset_dir, payload.kind)
    source_root = dataset_dir / "source_files"
    output_path = dataset_dir / "dataset.jsonl"
    vector_store_payload = None

    if payload.kind == "corpus":
        raw_data.build_raw_dataset(
            input_path=str(source_root),
            output_path=str(output_path),
            chunk_size=payload.chunkSize,
            chunk_overlap=payload.chunkOverlap,
        )
        generator_settings = {
            "chunkSize": payload.chunkSize,
            "chunkOverlap": payload.chunkOverlap,
        }
        if payload.ingestToPgvector:
            target_collection = (payload.collectionName or default_collection_name(dataset_name, user)).strip()
            try:
                vector_store_payload = ingest_dataset_source_to_vector_store(
                    dataset_dir=dataset_dir,
                    dataset_name=dataset_name,
                    user=user,
                    collection_name=target_collection,
                    chunk_size=payload.chunkSize,
                    chunk_overlap=payload.chunkOverlap,
                )
            except HTTPException as exc:
                vector_store_payload = {
                    "ingested": False,
                    "collectionName": target_collection,
                    "chunkSize": payload.chunkSize,
                    "chunkOverlap": payload.chunkOverlap,
                    "error": exc.detail if isinstance(exc.detail, str) else str(exc.detail),
                    "lastAttemptedAt": now_iso(),
                    "datasetName": dataset_name,
                    "backend": "pgvector",
                }
    elif payload.kind == "qa":
        try:
            QApair.build_qa_dataset(
                input_path=str(source_root),
                output_path=str(output_path),
                model_name=payload.modelName,
                api_base=payload.apiBase,
                num_pairs=payload.qaNumPairs,
                chunk_size=payload.qaChunkSize,
                chunk_overlap=payload.qaChunkOverlap,
                max_contexts_per_document=payload.qaMaxContextsPerDocument,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=clarify_generation_error(exc, payload.apiBase, "qa"),
            ) from exc
        generator_settings = {
            "modelName": payload.modelName,
            "apiBase": QApair.allowed_generation_api_base(payload.apiBase),
            "numPairs": payload.qaNumPairs,
            "chunkSize": payload.qaChunkSize,
            "chunkOverlap": payload.qaChunkOverlap,
            "maxContextsPerDocument": payload.qaMaxContextsPerDocument,
        }
    elif payload.kind == "benchmark":
        held_out_qa_path = dataset_dir / "held_out_qa_dataset.jsonl"
        try:
            generate_test_benchmark.generate_test_benchmark(
                input_path=str(source_root),
                qa_dataset_path=str(held_out_qa_path),
                benchmark_path=str(output_path),
                qa_generation_model=payload.modelName,
                qa_api_base=payload.apiBase,
                num_pairs=payload.qaNumPairs,
                chunk_size=payload.qaChunkSize,
                chunk_overlap=payload.qaChunkOverlap,
                max_contexts_per_document=payload.qaMaxContextsPerDocument,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=clarify_generation_error(exc, payload.apiBase, "benchmark"),
            ) from exc
        held_out_qa_path.unlink(missing_ok=True)
        generator_settings = {
            "modelName": payload.modelName,
            "apiBase": QApair.allowed_generation_api_base(payload.apiBase),
            "numPairs": payload.qaNumPairs,
            "chunkSize": payload.qaChunkSize,
            "chunkOverlap": payload.qaChunkOverlap,
            "maxContextsPerDocument": payload.qaMaxContextsPerDocument,
        }
    else:
        try:
            Instruction_set.build_instruction_dataset(
                input_path=str(source_root),
                output_path=str(output_path),
                model_name=payload.modelName,
                api_base=payload.apiBase,
                context_size=payload.instructionContextSize,
                context_overlap=payload.instructionContextOverlap,
                max_contexts_per_document=payload.instructionMaxContextsPerDocument,
                task_types=payload.taskTypes,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=clarify_generation_error(exc, payload.apiBase, "instruction"),
            ) from exc
        generator_settings = {
            "modelName": payload.modelName,
            "apiBase": QApair.allowed_generation_api_base(payload.apiBase),
            "contextSize": payload.instructionContextSize,
            "contextOverlap": payload.instructionContextOverlap,
            "maxContextsPerDocument": payload.instructionMaxContextsPerDocument,
            "taskTypes": payload.taskTypes or [],
        }

    manifest = {
        "id": dataset_id,
        "name": dataset_name,
        "kind": payload.kind,
        "description": f"Generated {payload.kind} dataset from uploaded source documents.",
        "source": "generated",
        "ownerId": user["id"],
        "storedFileName": output_path.name,
        "createdAt": now_iso(),
        "files": saved_files,
        "generator": {
            "mode": "generated",
            "settings": generator_settings,
        },
        "vectorStore": vector_store_payload,
    }
    write_dataset_manifest(dataset_dir, manifest)
    output_line_count = line_count(output_path)
    output_size_mb = file_size_mb(output_path)
    storage_metadata = dataset_storage.upload_dataset_artifact(
        output_path,
        user_id=user["id"],
        dataset_id=dataset_id,
        stored_file_name=output_path.name,
        mime_type="application/json",
    )
    manifest.update(storage_metadata)
    write_dataset_manifest(dataset_dir, manifest)
    db_store.upsert_dataset(
        {
            **manifest,
            "path": storage_metadata["path"],
            "datasetDir": "",
            "lineCount": output_line_count,
            "sizeMb": output_size_mb,
            "generator": manifest["generator"],
        }
    )
    remove_tree_if_exists(owner_dir)

    return {
        "id": dataset_id,
        "name": manifest["name"],
        "kind": payload.kind,
        "description": manifest["description"],
        "source": "generated",
        "ownerId": user["id"],
        "path": storage_metadata["path"],
        "lineCount": output_line_count,
        "sizeMb": output_size_mb,
        "createdAt": manifest["createdAt"],
        "files": saved_files,
        "vectorStore": manifest["vectorStore"],
        "storageProvider": manifest.get("storageProvider", "supabase"),
        "storageBucket": manifest.get("storageBucket", ""),
    }


def create_benchmark_dataset_from_corpus(
    corpus_dataset_id: str,
    payload: BenchmarkGenerationPayload,
    user: dict[str, Any],
) -> dict[str, Any]:
    dataset_storage.require_supabase_dataset_storage()
    corpus_dataset = dataset_by_id(corpus_dataset_id, user)
    if corpus_dataset["kind"] != "corpus":
        raise HTTPException(status_code=400, detail="Only corpus datasets can be used to generate benchmark datasets.")

    dataset_name = payload.name.strip()
    if dataset_name_exists(user, dataset_name):
        raise HTTPException(status_code=400, detail=f"A dataset named '{dataset_name}' already exists in this account.")

    owner_dir = Path(tempfile.mkdtemp(prefix=f"daltp_datasets_{user['id']}_"))
    dataset_id = f"user-{slugify(dataset_name)}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    dataset_dir = owner_dir / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)

    corpus_jsonl_path = dataset_dir / "corpus_dataset.jsonl"
    qa_output_path = dataset_dir / "held_out_qa_dataset.jsonl"
    benchmark_output_path = dataset_dir / "benchmark.jsonl"
    dataset_storage.copy_dataset_artifact_to_path(corpus_dataset, corpus_jsonl_path)

    try:
        generate_test_benchmark.generate_test_benchmark(
            input_path=None,
            corpus_jsonl_path=str(corpus_jsonl_path),
            qa_dataset_path=str(qa_output_path),
            benchmark_path=str(benchmark_output_path),
            qa_generation_model=payload.qaGenerationModel,
            qa_api_base=payload.qaApiBase,
            num_pairs=payload.numPairs,
            chunk_size=payload.chunkSize,
            chunk_overlap=payload.chunkOverlap,
            max_contexts_per_document=payload.maxContextsPerDocument,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=clarify_generation_error(exc, payload.qaApiBase, "benchmark"),
        ) from exc

    saved_files = [
        {
            "name": corpus_dataset["name"],
            "datasetId": corpus_dataset["id"],
            "kind": corpus_dataset["kind"],
            "storageProvider": corpus_dataset.get("storageProvider", "supabase"),
        }
    ]
    manifest = {
        "id": dataset_id,
        "name": dataset_name,
        "kind": "benchmark",
        "description": f"Generated benchmark dataset from corpus dataset {corpus_dataset['name']}.",
        "source": "generated",
        "ownerId": user["id"],
        "storedFileName": benchmark_output_path.name,
        "createdAt": now_iso(),
        "files": saved_files,
        "vectorStore": None,
        "generator": {
            "mode": "benchmark_from_corpus",
            "sourceDatasetId": corpus_dataset["id"],
            "sourceDatasetName": corpus_dataset["name"],
            "settings": {
                "modelName": payload.qaGenerationModel,
                "apiBase": QApair.allowed_generation_api_base(payload.qaApiBase),
                "numPairs": payload.numPairs,
                "chunkSize": payload.chunkSize,
                "chunkOverlap": payload.chunkOverlap,
                "maxContextsPerDocument": payload.maxContextsPerDocument,
            },
        },
    }
    write_dataset_manifest(dataset_dir, manifest)
    output_line_count = line_count(benchmark_output_path)
    output_size_mb = file_size_mb(benchmark_output_path)
    storage_metadata = dataset_storage.upload_dataset_artifact(
        benchmark_output_path,
        user_id=user["id"],
        dataset_id=dataset_id,
        stored_file_name=benchmark_output_path.name,
        mime_type="application/json",
    )
    manifest.update(storage_metadata)
    write_dataset_manifest(dataset_dir, manifest)
    db_store.upsert_dataset(
        {
            **manifest,
            "path": storage_metadata["path"],
            "datasetDir": "",
            "lineCount": output_line_count,
            "sizeMb": output_size_mb,
            "generator": manifest["generator"],
        }
    )

    remove_tree_if_exists(owner_dir)

    return {
        "id": dataset_id,
        "name": manifest["name"],
        "kind": manifest["kind"],
        "description": manifest["description"],
        "source": manifest["source"],
        "ownerId": user["id"],
        "path": storage_metadata["path"],
        "lineCount": output_line_count,
        "sizeMb": output_size_mb,
        "createdAt": manifest["createdAt"],
        "files": saved_files,
        "vectorStore": manifest["vectorStore"],
        "storageProvider": manifest.get("storageProvider", "supabase"),
        "storageBucket": manifest.get("storageBucket", ""),
    }


def ingest_dataset_to_vector_store(dataset_id: str, payload: DatasetVectorIngestPayload, user: dict[str, Any]) -> dict[str, Any]:
    dataset = dataset_by_id(dataset_id, user)
    if dataset["kind"] != "corpus":
        raise HTTPException(status_code=400, detail="Only corpus datasets can be prepared for RAG search.")

    collection_key = scoped_collection_key(user, payload.collectionName.strip())
    with tempfile.TemporaryDirectory(prefix="daltp_pgvector_") as temp_dir:
        corpus_path = Path(temp_dir) / "corpus.jsonl"
        dataset_storage.copy_dataset_artifact_to_path(dataset, corpus_path)
        try:
            ingest_summary = data_ingestion.ingest_jsonl_dataset(
                input_path=str(corpus_path),
                collection_name=collection_key,
            )
        except Exception as exc:
            message = credentials.redact(str(exc))
            problem = openrouter_problem(message)
            if problem is None and "chunks, more than the limit" in message:
                problem = message
            if problem:
                raise RuntimeError(problem) from exc
            raise

    manifest = {
        "id": dataset["id"],
        "name": dataset["name"],
        "kind": dataset["kind"],
        "description": dataset.get("description", ""),
        "source": dataset.get("source", "generated"),
        "ownerId": user["id"],
        "storedFileName": dataset.get("storedFileName") or Path(dataset["path"]).name,
        "createdAt": dataset.get("createdAt", now_iso()),
        "files": dataset.get("files", []),
        "generator": dataset.get("generator"),
        "vectorStore": {
            "ingested": True,
            "collectionName": payload.collectionName.strip(),
            "collectionKey": collection_key,
            "chunkSize": payload.chunkSize,
            "chunkOverlap": payload.chunkOverlap,
            "documentsProcessed": ingest_summary.get("documents_processed", 0),
            "chunksCreated": ingest_summary.get("chunks_created", 0),
            "ingestedAt": now_iso(),
            "ingestedBy": user["id"],
            "datasetName": dataset["name"],
            "backend": "pgvector",
        },
    }
    db_store.upsert_dataset(
        {
            **manifest,
            "path": dataset["path"],
            "datasetDir": "",
            "lineCount": dataset.get("lineCount"),
            "sizeMb": dataset.get("sizeMb"),
            "storageProvider": dataset.get("storageProvider", "supabase"),
            "storageBucket": dataset.get("storageBucket", ""),
            "generator": manifest.get("generator"),
        }
    )
    return dataset_by_id(dataset_id, user)


def copy_dataset_into_bundle(dataset: dict[str, Any], datasets_dir: Path) -> dict[str, Any]:
    stored_file_name = dataset.get("storedFileName") or Path(dataset["path"]).name
    suffix = Path(stored_file_name).suffix or ".jsonl"
    bundle_file_name = f"{dataset['kind']}_{slugify(dataset['name'])}_{dataset['id']}{suffix}"
    target_path = datasets_dir / bundle_file_name
    dataset_storage.copy_dataset_artifact_to_path(dataset, target_path)
    return {
        "id": dataset["id"],
        "name": dataset["name"],
        "kind": dataset["kind"],
        "source": dataset["source"],
        "relativePath": f"datasets/{bundle_file_name}",
        "lineCount": dataset.get("lineCount", 0),
        "sizeMb": dataset.get("sizeMb", 0),
    }


def deep_merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_config_from_payload(payload: RunBundlePayload, copied_datasets: list[dict[str, Any]]) -> dict[str, Any]:
    base = default_training_config()
    if not base:
        base = {"training": {}, "model": {}, "datasets": {}, "quantization": {}, "lora": {}}

    config = json.loads(json.dumps(base))
    config.setdefault("model", {})
    config.setdefault("training", {})
    config.setdefault("datasets", {})
    config.setdefault("quantization", {})
    config.setdefault("lora", {})

    config["model"]["name"] = payload.baseModel
    config["lora"]["r"] = payload.loraRank
    config["training"]["output_dir"] = training_output_dir_for_execution(payload.runName)

    dataset_mapping = {entry["kind"]: entry["relativePath"] for entry in copied_datasets}
    if "qa" in dataset_mapping:
        config["datasets"]["qa"] = dataset_mapping["qa"]
    if "instruction" in dataset_mapping:
        config["datasets"]["instruction"] = dataset_mapping["instruction"]

    if payload.configMode == "preset":
        preset = preset_by_id(payload.presetId)
        if preset:
            defaults = preset["manualDefaults"]
            config["training"].update(
                {
                    "learning_rate": defaults["learningRate"],
                    "num_train_epochs": defaults["epochs"],
                    "per_device_train_batch_size": defaults["batchSize"],
                    "gradient_accumulation_steps": defaults["gradientAccumulationSteps"],
                    "max_length": defaults["maxLength"],
                    "dtype": defaults["dtype"],
                }
            )
            config["training"]["bf16"] = defaults["dtype"] == "bfloat16"
            config["training"]["fp16"] = defaults["dtype"] == "float16"
            config["quantization"]["load_in_4bit"] = defaults["loadIn4bit"] if payload.peftMethod == "qlora" else False
    elif payload.configMode == "manual" and payload.manualConfig:
        manual = payload.manualConfig.model_dump(exclude_none=True)
        if "learningRate" in manual:
            config["training"]["learning_rate"] = manual["learningRate"]
        if "epochs" in manual:
            config["training"]["num_train_epochs"] = manual["epochs"]
        if "batchSize" in manual:
            config["training"]["per_device_train_batch_size"] = manual["batchSize"]
        if "gradientAccumulationSteps" in manual:
            config["training"]["gradient_accumulation_steps"] = manual["gradientAccumulationSteps"]
        if "maxLength" in manual:
            config["training"]["max_length"] = manual["maxLength"]
        if "dtype" in manual:
            config["training"]["dtype"] = manual["dtype"]
            config["training"]["bf16"] = manual["dtype"] == "bfloat16"
            config["training"]["fp16"] = manual["dtype"] == "float16"
        if "loadIn4bit" in manual:
            config["quantization"]["load_in_4bit"] = manual["loadIn4bit"] if payload.peftMethod == "qlora" else False
    elif payload.configMode == "upload" and payload.uploadedConfigText:
        try:
            uploaded_config = json.loads(payload.uploadedConfigText)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Uploaded config is not valid JSON: {exc}") from exc
        if not isinstance(uploaded_config, dict):
            raise HTTPException(status_code=400, detail="Uploaded config must be a JSON object.")
        config = deep_merge_config(config, uploaded_config)

    if payload.peftMethod == "lora":
        config["quantization"]["load_in_4bit"] = False

    config.setdefault("model", {})
    config.setdefault("training", {})
    config.setdefault("datasets", {})
    config.setdefault("quantization", {})
    config.setdefault("lora", {})

    config["datasets"]["qa"] = dataset_mapping["qa"]
    config["datasets"]["instruction"] = dataset_mapping["instruction"]
    config["training"]["output_dir"] = training_output_dir_for_execution(payload.runName)
    config.setdefault("metadata", {})
    config["metadata"]["run_name"] = payload.runName
    config["metadata"]["selected_base_model"] = payload.baseModel
    config["metadata"]["selected_peft_method"] = payload.peftMethod
    config["metadata"]["selected_lora_rank"] = payload.loraRank

    return config


def create_bundle_manifest(payload: RunBundlePayload, user: dict[str, Any]) -> dict[str, Any]:
    bundle_storage.require_supabase_bundle_storage()
    run_name = payload.runName.strip()
    if bundle_run_name_exists(user["id"], run_name):
        raise HTTPException(status_code=400, detail=f"A prepared run named '{run_name}' already exists in this account.")
    if len(list_bundles(user["id"])) >= MAX_BUNDLES_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=f"This account has reached its limit of {MAX_BUNDLES_PER_USER} prepared runs. Remove one you no longer need, then try again.",
        )

    owner_dir = Path(tempfile.mkdtemp(prefix=f"daltp_bundles_{user['id']}_"))

    bundle_id = f"{slugify(run_name)}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    bundle_dir = owner_dir / bundle_id
    datasets_dir = bundle_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    qa_dataset = dataset_by_id(payload.qaDatasetId, user)
    instruction_dataset = dataset_by_id(payload.instructionDatasetId, user)

    copied_datasets = [
        copy_dataset_into_bundle(qa_dataset, datasets_dir),
        copy_dataset_into_bundle(instruction_dataset, datasets_dir),
    ]

    config = build_config_from_payload(payload, copied_datasets)
    config_path = bundle_dir / "training_config.json"
    write_json(config_path, config)

    colab_commands = [
        "pip install -r requirements.txt",
        "python -m backend.training.trainer --config /content/training_config.json",
    ]

    instructions = {
        "colab": [
            "Upload the extracted bundle into your Colab session or mount Drive.",
            "Copy training_config.json and the datasets folder into the DALTP repo or /content workspace.",
            "Run the Colab command set after installing the required dependencies.",
        ],
    }

    manifest = {
        "id": bundle_id,
        "runName": run_name,
        "executionMode": payload.executionMode,
        "baseModel": payload.baseModel,
        "peftMethod": payload.peftMethod,
        "loraRank": payload.loraRank,
        "qaDatasetId": payload.qaDatasetId,
        "instructionDatasetId": payload.instructionDatasetId,
        "configMode": payload.configMode,
        "presetId": payload.presetId,
        "ownerId": user["id"],
        "createdAt": now_iso(),
        "datasets": copied_datasets,
        "commands": {"colab": colab_commands},
        "instructions": instructions,
    }
    write_json(bundle_dir / "manifest.json", manifest)
    archive_path = bundle_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_path in bundle_dir.rglob("*"):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(bundle_dir))
    storage_metadata = bundle_storage.upload_bundle_archive(
        archive_path,
        user_id=user["id"],
        bundle_id=bundle_id,
    )
    db_store.upsert_bundle(
        {
            **manifest,
            "bundleDir": "",
            "archivePath": storage_metadata["archivePath"],
            "storageProvider": storage_metadata["storageProvider"],
            "storageBucket": storage_metadata["storageBucket"],
        }
    )
    archive_size_mb = file_size_mb(archive_path)
    remove_tree_if_exists(owner_dir)

    return {
        "id": bundle_id,
        "runName": manifest["runName"],
        "executionMode": manifest["executionMode"],
        "baseModel": manifest["baseModel"],
        "peftMethod": manifest["peftMethod"],
        "loraRank": manifest["loraRank"],
        "qaDatasetId": manifest["qaDatasetId"],
        "instructionDatasetId": manifest["instructionDatasetId"],
        "configMode": manifest["configMode"],
        "createdAt": manifest["createdAt"],
        "archiveSizeMb": archive_size_mb,
        "commands": manifest["commands"],
        "downloadUrl": f"/api/run-bundles/{bundle_id}/download",
    }


def start_dataset_generation_job(payload: DatasetGeneratePayload, user: dict[str, Any], api_key: str | None = None) -> dict[str, Any]:
    dataset_name = payload.name.strip()
    if dataset_name_exists(user, dataset_name):
        raise HTTPException(status_code=400, detail=f"A dataset named '{dataset_name}' already exists in this account.")
    ensure_dataset_quota(user)
    if payload.kind != "corpus" or payload.ingestToPgvector:
        require_ai_key(api_key)
    job, path = create_job(
        user,
        "dataset-generation",
        f"Generate {payload.kind} dataset",
        {"datasetName": payload.name.strip(), "kind": payload.kind},
    )

    def runner(job_path: Path) -> None:
        update_job_manifest(job_path, status="running")
        append_job_log(job_path, f"Generating {payload.kind} dataset '{payload.name.strip()}'...\n")
        try:
            dataset = create_generated_dataset(payload, user)
            update_job_manifest(job_path, status="completed", result={"dataset": dataset})
            append_job_log(job_path, f"Completed dataset generation for {dataset['name']}.\n")
        except Exception as exc:
            append_job_log(job_path, traceback.format_exc() + "\n")
            detail = exc.detail if isinstance(exc, HTTPException) and isinstance(exc.detail, str) else None
            update_job_manifest(job_path, status="failed", error=detail or summarize_evaluation_failure(exc, job_path))

    start_background_job(path, runner, api_key)
    return job


def start_vector_ingestion_job(
    dataset_id: str, payload: DatasetVectorIngestPayload, user: dict[str, Any], api_key: str | None = None
) -> dict[str, Any]:
    dataset = dataset_by_id(dataset_id, user)
    if dataset["kind"] != "corpus":
        raise HTTPException(status_code=400, detail="Only corpus datasets can be prepared for RAG search.")
    require_ai_key(api_key)
    job, path = create_job(
        user,
        "vector-ingestion",
        f"Ingest {dataset['name']} to pgvector",
        {"datasetId": dataset_id, "collectionName": payload.collectionName},
    )

    def runner(job_path: Path) -> None:
        update_job_manifest(job_path, status="running")
        append_job_log(job_path, f"Ingesting corpus dataset '{dataset['name']}' into pgvector namespace {payload.collectionName}...\n")
        try:
            refreshed = ingest_dataset_to_vector_store(dataset_id, payload, user)
            update_job_manifest(job_path, status="completed", result={"dataset": refreshed})
            append_job_log(job_path, f"Completed pgvector ingestion for {refreshed['name']}.\n")
        except Exception as exc:
            append_job_log(job_path, traceback.format_exc() + "\n")
            update_job_manifest(job_path, status="failed", error=sanitize_user_visible_error(str(exc)))

    start_background_job(path, runner, api_key)
    return job


FINE_TUNED_MODES = {"fine_tuned", "fine_tuned_rag"}
MODE_LABELS = {"base": "Base", "rag": "RAG", "fine_tuned": "Fine-tuned", "fine_tuned_rag": "Fine-tuned + RAG"}


def parse_uploaded_predictions(upload: DatasetUploadFile, label: str) -> dict[str, str]:
    """Read a predictions JSONL made with the Colab kit: one {"id", "prediction"} per line."""
    try:
        raw = upload_bytes(upload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"{label} answers: the file could not be read.") from exc
    if len(raw) > MAX_PREDICTION_FILE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"{label} answers: the file is larger than {MAX_PREDICTION_FILE_MB} MB.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"{label} answers: the file is not UTF-8 text.") from exc

    predictions: dict[str, str] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"{label} answers: line {line_number} is not valid JSON.") from exc
        if not isinstance(record, dict):
            raise HTTPException(status_code=400, detail=f"{label} answers: line {line_number} should be a JSON object.")
        sample_id = record.get("id")
        prediction = record.get("prediction")
        if not isinstance(sample_id, (str, int)) or isinstance(sample_id, bool) or str(sample_id).strip() == "":
            raise HTTPException(status_code=400, detail=f"{label} answers: line {line_number} has no id.")
        if not isinstance(prediction, str):
            raise HTTPException(status_code=400, detail=f"{label} answers: line {line_number} has no prediction text.")
        key = str(sample_id)
        if key in predictions:
            raise HTTPException(status_code=400, detail=f"{label} answers: id {key[:40]} appears more than once.")
        predictions[key] = prediction[:MAX_PREDICTION_CHARS]
        if len(predictions) > MAX_BENCHMARK_SAMPLES:
            raise HTTPException(status_code=400, detail=f"{label} answers: more than {MAX_BENCHMARK_SAMPLES} answers.")
    if not predictions:
        raise HTTPException(status_code=400, detail=f"{label} answers: the file has no answers.")
    return predictions


def load_benchmark_samples(benchmark_path: Path) -> list[dict[str, Any]]:
    samples = generate_predictions.build_benchmark_samples(str(benchmark_path))
    if len(samples) > MAX_BENCHMARK_SAMPLES:
        raise RuntimeError(
            f"This benchmark has {len(samples)} questions, more than the limit of {MAX_BENCHMARK_SAMPLES}. "
            "Use a smaller benchmark dataset."
        )
    return samples


def write_uploaded_predictions(
    samples: list[dict[str, Any]], predictions: dict[str, str], mode: str, output_path: Path
) -> None:
    missing = [sample["id"] for sample in samples if str(sample["id"]) not in predictions]
    if missing:
        raise RuntimeError(
            f"The Colab predictions for {MODE_LABELS[mode]} are missing answers for {len(missing)} of {len(samples)} "
            "benchmark questions. Make the Colab kit from this same benchmark dataset, then upload its answers."
        )
    with output_path.open("w", encoding="utf-8") as file_handle:
        for sample in samples:
            record = {
                "id": sample["id"],
                "question": sample["question"],
                "prediction": predictions[str(sample["id"])],
                "system_name": f"{mode}_model",
                "mode": mode,
                "source": "colab",
            }
            file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def start_evaluation_job(payload: EvaluationJobPayload, user: dict[str, Any], api_key: str | None = None) -> dict[str, Any]:
    run_name = payload.runName.strip()
    selected_modes = []
    if payload.runBase:
        selected_modes.append("base")
    if payload.runRag:
        selected_modes.append("rag")
    if payload.runFineTuned:
        selected_modes.append("fine_tuned")
    if payload.runFineTunedRag:
        selected_modes.append("fine_tuned_rag")
    # Run fine-tuned+RAG before fine-tuned so retrieval happens before the first
    # Modal call. The plain fine-tuned call can then reuse the warm GPU container.
    selected_modes.sort(key=lambda mode: {"base": 0, "rag": 1, "fine_tuned_rag": 2, "fine_tuned": 3}.get(mode, 99))
    if not selected_modes:
        raise HTTPException(status_code=400, detail="Select at least one evaluation mode.")

    fine_tuned_selected = [mode for mode in selected_modes if mode in FINE_TUNED_MODES]
    use_modal_gpu = bool(fine_tuned_selected) and payload.fineTunedSource == "modal"

    corpus_dataset = dataset_by_id(payload.corpusDatasetId, user) if payload.corpusDatasetId else None
    collection_name = dataset_collection_key(corpus_dataset)
    selected_model = None
    if use_modal_gpu:
        if not modal_evaluation_endpoint():
            raise HTTPException(
                status_code=400,
                detail="This DALTP server doesn't run fine-tuned models itself. Choose Colab for the fine-tuned answers.",
            )
        if not payload.modelId:
            raise HTTPException(status_code=400, detail="Choose a model artifact for fine-tuned evaluation.")
        selected_model = model_artifact_by_id(payload.modelId, user["id"])
        if (selected_model.get("storageProvider") or "azure_blob") != "azure_blob" or not selected_model.get("archivePath"):
            raise HTTPException(
                status_code=400,
                detail="The selected model artifact is missing the files needed for fine-tuned evaluation. Please re-import the model artifact and try again.",
            )
    elif payload.modelId:
        selected_model = model_artifact_by_id(payload.modelId, user["id"])

    uploaded_predictions: dict[str, dict[str, str]] = {}
    if fine_tuned_selected and not use_modal_gpu:
        uploads = {"fine_tuned": payload.fineTunedPredictions, "fine_tuned_rag": payload.fineTunedRagPredictions}
        for mode in fine_tuned_selected:
            if uploads[mode] is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Upload the {MODE_LABELS[mode]} answers file from the Colab kit, or leave {MODE_LABELS[mode]} out of this run.",
                )
            uploaded_predictions[mode] = parse_uploaded_predictions(uploads[mode], MODE_LABELS[mode])

    if any(mode in {"rag", "fine_tuned_rag"} for mode in selected_modes if mode not in uploaded_predictions) and not collection_name:
        raise HTTPException(status_code=400, detail="RAG evaluation needs a corpus dataset that has been prepared for search. Please ingest the corpus dataset first, then try again.")
    if not payload.benchmarkDatasetId:
        raise HTTPException(status_code=400, detail="Choose a benchmark dataset.")
    benchmark_dataset = dataset_by_id(payload.benchmarkDatasetId, user)
    if evaluation_run_name_exists(user["id"], run_name):
        raise HTTPException(status_code=400, detail=f"An evaluation run named '{run_name}' already exists.")
    ensure_eval_run_quota(user)
    needs_key = any(mode in {"base", "rag"} for mode in selected_modes) or (use_modal_gpu and "fine_tuned_rag" in selected_modes)
    if needs_key:
        require_ai_key(api_key)

    def fine_tuned_provider(mode: str) -> str | None:
        if mode not in selected_modes:
            return None
        return "modal" if use_modal_gpu else "colab"

    providers = {
        "base": "openrouter" if "base" in selected_modes else None,
        "rag": "openrouter" if "rag" in selected_modes else None,
        "fineTuned": fine_tuned_provider("fine_tuned"),
        "fineTunedRag": fine_tuned_provider("fine_tuned_rag"),
    }

    run_id = f"{slugify(run_name)}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    run_dir = Path(tempfile.mkdtemp(prefix=f"daltp_eval_{user['id']}_")) / run_id
    created_at = now_iso()
    openrouter_eval_model = default_evaluation_openrouter_model()
    job_metadata = {
        "runId": run_id,
        "modes": selected_modes,
        "benchmarkMode": "existing",
        "selectedModes": selected_modes,
        "completedModes": [],
        "currentStep": "queued",
        "totalModes": len(selected_modes),
        "benchmarkDatasetId": payload.benchmarkDatasetId,
        "corpusDatasetId": payload.corpusDatasetId,
        "modelId": selected_model["id"] if selected_model else None,
        "modelName": selected_model["name"] if selected_model else None,
        "providers": providers,
    }
    job, path = create_job(user, "evaluation", f"Evaluate {run_name}", job_metadata)

    def runner(job_path: Path) -> None:
        base_metadata = {**job_metadata, "currentStep": "running", "completedModes": []}
        update_job_manifest(job_path, status="running", metadata=base_metadata)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_manifest = {
            "id": run_id,
            "runName": run_name,
            "ownerId": user["id"],
            "createdAt": created_at,
            "createdBy": user["email"],
            "type": "evaluation",
            "modelId": selected_model["id"] if selected_model else None,
            "modelName": selected_model["name"] if selected_model else None,
            "providers": providers,
        }
        write_json(run_dir / RUN_MANIFEST_FILE, run_manifest)
        db_store.upsert_eval_run(
            run_id=run_id,
            owner_id=user["id"],
            run_name=run_name,
            created_at=created_at,
            updated_at=created_at,
            created_by=user["email"],
            run_dir=str(run_dir),
            manifest=run_manifest,
        )
        benchmark_path = run_dir / "benchmark.jsonl"
        prediction_files: dict[str, Path] = {}
        base_model_name = (selected_model or {}).get("baseModel") or "meta-llama/Meta-Llama-3.1-8B-Instruct"
        reserved_usd = 0.0
        try:
            adapter_url = None
            if use_modal_gpu and selected_model:
                adapter_url = model_storage.create_model_archive_signed_url(selected_model)

            dataset_storage.copy_dataset_artifact_to_path(benchmark_dataset, benchmark_path)
            benchmark_samples = load_benchmark_samples(benchmark_path)
            append_job_log(job_path, f"Using existing benchmark dataset {benchmark_dataset['name']} ({len(benchmark_samples)} questions).\n")

            for mode in selected_modes:
                base_metadata["currentStep"] = f"running_{mode}"
                update_job_manifest(job_path, metadata=base_metadata)
                output_path = run_dir / f"{mode}_predictions.jsonl"
                if mode in uploaded_predictions:
                    append_job_log(job_path, f"Using uploaded Colab answers for {MODE_LABELS[mode]}.\n")
                    write_uploaded_predictions(benchmark_samples, uploaded_predictions[mode], mode, output_path)
                else:
                    provider = "modal" if mode in FINE_TUNED_MODES else "openrouter"
                    command = [
                        sys.executable,
                        "-m",
                        "backend.evaluation.generate_predictions",
                        "--benchmark",
                        str(benchmark_path),
                        "--output",
                        str(output_path),
                        "--system-name",
                        f"{mode}_model",
                        "--mode",
                        mode,
                        "--provider",
                        provider,
                        "--base-model",
                        base_model_name,
                        "--top-k",
                        str(payload.topK),
                        "--max-new-tokens",
                        str(payload.maxNewTokens),
                        "--temperature",
                        str(payload.temperature),
                    ]
                    if provider == "openrouter":
                        command.extend(
                            [
                                "--remote-model",
                                openrouter_eval_model,
                                "--api-base",
                                default_evaluation_openrouter_api_base(),
                            ]
                        )
                    if mode in {"rag", "fine_tuned_rag"}:
                        command.extend(["--collection", collection_name])
                    if mode in FINE_TUNED_MODES:
                        command.extend(
                            [
                                "--model-id",
                                selected_model["id"],
                                "--model-artifact-name",
                                selected_model["name"],
                                "--adapter-url",
                                adapter_url,
                                "--adapter-cache-key",
                                selected_model["archivePath"],
                                "--peft-method",
                                selected_model.get("peftMethod") or "qlora",
                            ]
                        )
                        if selected_model.get("loraRank") is not None:
                            command.extend(["--lora-rank", str(selected_model["loraRank"])])
                    append_job_log(job_path, f"Running prediction mode {mode}...\n")
                    run_logged_command(command, cwd=ROOT_DIR, path=job_path, step_label=f"Prediction generation ({mode})")
                prediction_files[mode] = output_path
                base_metadata["completedModes"] = [*base_metadata["completedModes"], mode]
                base_metadata["currentStep"] = f"completed_{mode}"
                update_job_manifest(job_path, metadata=base_metadata)

            base_metadata["currentStep"] = "scoring"
            update_job_manifest(job_path, metadata=base_metadata)
            bertscore_backend, reserved_usd = plan_bertscore(len(benchmark_samples) * len(prediction_files))
            compare_command = [
                sys.executable,
                "-m",
                "backend.evaluation.compare_model_outputs",
                "--benchmark",
                str(benchmark_path),
                "--output-dir",
                str(run_dir / "scored"),
                "--bertscore-backend",
                bertscore_backend,
            ]
            mode_flag_map = {
                "base": "--base-predictions",
                "rag": "--rag-predictions",
                "fine_tuned": "--fine-tuned-predictions",
                "fine_tuned_rag": "--fine-tuned-rag-predictions",
            }
            for mode_name, path_value in prediction_files.items():
                compare_command.extend([mode_flag_map[mode_name], str(path_value)])

            append_job_log(job_path, "Scoring model outputs...\n")
            run_logged_command(compare_command, cwd=ROOT_DIR, path=job_path, step_label="Evaluation scoring")
            summary_payload = load_json(run_dir / "scored" / "comparison_summary.json", {})
            if isinstance(summary_payload, dict):
                settle_bertscore(reserved_usd, summary_payload.get("bertscore"))
                reserved_usd = 0.0
            base_metadata["currentStep"] = "saving_report"
            update_job_manifest(job_path, metadata=base_metadata)
            append_job_log(job_path, "Saving evaluation report...\n")
            persist_evaluation_run_artifact(
                run_id=run_id,
                user=user,
                run_name=run_name,
                run_dir=run_dir,
                manifest=run_manifest,
                summary=summary_payload if isinstance(summary_payload, dict) else None,
                created_at=created_at,
            )
            update_job_manifest(
                job_path,
                status="completed",
                metadata={**base_metadata, "currentStep": "completed"},
                result={"runId": run_id},
            )
            append_job_log(job_path, f"Evaluation completed for run {run_id}.\n")
        except Exception as exc:
            append_job_log(job_path, traceback.format_exc() + "\n")
            if run_dir.exists():
                try:
                    persist_evaluation_run_artifact(
                        run_id=run_id,
                        user=user,
                        run_name=run_name,
                        run_dir=run_dir,
                        manifest=run_manifest,
                        summary=None,
                        created_at=created_at,
                    )
                except Exception as persist_exc:
                    append_job_log(job_path, f"Failed to persist evaluation artifact: {persist_exc}\n")
            update_job_manifest(job_path, status="failed", error=summarize_evaluation_failure(exc, job_path))
        finally:
            remove_tree_if_exists(run_dir.parent)

    start_background_job(path, runner, api_key)
    return job


def build_colab_kit(payload: ColabKitPayload, user: dict[str, Any], api_key: str | None) -> tuple[str, bytes]:
    modes = list(dict.fromkeys(payload.modes))
    if any(mode not in FINE_TUNED_MODES for mode in modes):
        raise HTTPException(status_code=400, detail="A Colab kit is for the Fine-tuned and Fine-tuned + RAG modes.")
    benchmark_dataset = dataset_by_id(payload.benchmarkDatasetId, user)
    collection_name = None
    if "fine_tuned_rag" in modes:
        corpus_dataset = dataset_by_id(payload.corpusDatasetId, user) if payload.corpusDatasetId else None
        collection_name = dataset_collection_key(corpus_dataset)
        if not collection_name:
            raise HTTPException(
                status_code=400,
                detail="Fine-tuned + RAG needs a corpus dataset that has been prepared for search. Ingest the corpus dataset first.",
            )
        require_ai_key(api_key)

    with tempfile.TemporaryDirectory(prefix="daltp_kit_") as temp_dir:
        benchmark_path = Path(temp_dir) / "benchmark.jsonl"
        dataset_storage.copy_dataset_artifact_to_path(benchmark_dataset, benchmark_path)
        try:
            samples = load_benchmark_samples(benchmark_path)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=sanitize_user_visible_error(str(exc))) from exc
        with credentials.use_openrouter_key(api_key):
            try:
                prompts = colab_kit.build_prompts(samples, modes, collection_name, payload.topK)
            except Exception as exc:
                message = credentials.redact(str(exc))
                raise HTTPException(
                    status_code=400,
                    detail=openrouter_problem(message) or "DALTP could not look up the RAG context for this kit. Please try again.",
                ) from exc

    archive = colab_kit.build_archive(
        prompts=prompts,
        benchmark_name=benchmark_dataset["name"],
        base_model=payload.baseModel,
        max_new_tokens=payload.maxNewTokens,
        temperature=payload.temperature,
    )
    file_name = f"daltp-colab-kit-{slugify(benchmark_dataset['name'])}.zip"
    return file_name, archive


@app.on_event("startup")
def startup() -> None:
    db_store.initialize_metadata_store()
    # A restart ends every background thread, so nothing is still running.
    db_store.fail_unfinished_jobs(
        "The server restarted while this job was running. Please start it again.",
        now_iso(),
    )
    db_store.delete_expired_sessions((datetime.now(timezone.utc) - timedelta(days=SESSION_IDLE_DAYS)).isoformat())


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/auth/register")
def register(payload: RegisterPayload, request: Request) -> dict[str, Any]:
    if not REGISTER_LIMITER.allow(client_ip(request)):
        raise HTTPException(status_code=429, detail="Too many sign-ups from this network. Try again in an hour.")
    if "@" not in payload.email:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")
    existing = db_store.get_user_by_email(payload.email.lower())
    if existing:
        raise HTTPException(status_code=409, detail="An account with that email already exists.")

    password_hash, password_salt = hash_password(payload.password)
    user = {
        "id": f"user-{secrets.token_hex(8)}",
        "name": payload.name.strip(),
        "email": payload.email.lower(),
        "passwordHash": password_hash,
        "passwordSalt": password_salt,
        "createdAt": now_iso(),
    }
    db_store.upsert_user(user)

    token = create_session_token(user["id"])
    return {
        "token": token,
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "createdAt": user["createdAt"],
            "workspace": workspace_summary_for_user(user),
        },
    }


@app.post("/api/auth/login")
def login(payload: LoginPayload, request: Request) -> dict[str, Any]:
    if not LOGIN_IP_LIMITER.allow(client_ip(request)) or not LOGIN_EMAIL_LIMITER.allow(payload.email.strip().lower()):
        raise HTTPException(status_code=429, detail="Too many sign-in attempts. Wait 15 minutes, then try again.")
    if "@" not in payload.email:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")
    user = db_store.get_user_by_email(payload.email.lower())
    if not user or not verify_password(payload.password, user["passwordHash"], user["passwordSalt"]):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")

    token = create_session_token(user["id"])
    return {
        "token": token,
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "createdAt": user["createdAt"],
            "workspace": workspace_summary_for_user(user),
        },
    }


@app.get("/api/auth/me")
def auth_me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "createdAt": user["createdAt"],
            "workspace": workspace_summary_for_user(user),
        }
    }


@app.post("/api/auth/logout")
def logout(user: dict[str, Any] = Depends(get_current_user), authorization: str | None = Header(default=None)) -> dict[str, str]:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        db_store.delete_session(token)
    return {"status": "logged_out"}


@app.get("/api/platform/options")
def get_platform_options(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {**options_payload(), "features": features_payload()}


@app.get("/api/dashboard")
def get_dashboard(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return build_dashboard_payload(user)


@app.get("/api/runs")
def get_runs(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    runs = []
    for run in list_runs_for_user(user["id"]):
        summary = run.get("summary") or {}
        if not summary.get("systems"):
            continue
        manifest = load_run_manifest(run)
        runs.append(
            {
                "id": run["id"],
                "name": manifest.get("runName", run["runName"]),
                "updatedAt": run.get("updatedAt") or run.get("createdAt"),
                "hasScoredOutputs": True,
                "downloadUrl": f"/api/runs/{run['id']}/download",
            }
        )
    return {"runs": runs}


@app.get("/api/runs/{run_id}/summary")
def get_run_summary(run_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    run = run_record_for_user(run_id, user["id"])
    return summary_from_run(run)


@app.get("/api/runs/{run_id}/download")
def download_run_archive(run_id: str, user: dict[str, Any] = Depends(get_current_user)) -> Response:
    run = run_record_for_user(run_id, user["id"])
    ensure_scored_evaluation_run(run)
    payload = evaluation_storage.download_evaluation_archive_bytes(run)
    file_name = f"{slugify(load_run_manifest(run).get('runName', run['runName']))}.zip"
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
    )


@app.delete("/api/runs/{run_id}")
def remove_run(run_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    delete_evaluation_run(run_id, user)
    return {"status": "deleted"}


@app.get("/api/datasets")
def get_datasets(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"datasets": dataset_catalog(user)}


@app.get("/api/models")
def get_models(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"models": list_model_artifacts(user["id"])}


@app.post("/api/models/import")
def import_model(payload: ModelImportPayload, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    artifact = import_model_artifact(payload, user)
    return {"model": artifact}


@app.post("/api/models/import-archive")
async def import_model_archive(
    name: str = Form(...),
    source: str = Form(default="imported"),
    baseModel: str = Form(...),
    peftMethod: str = Form(...),
    loraRank: int | None = Form(default=None),
    archive: UploadFile = File(...),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    if Path(archive.filename or "").suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Upload a .zip archive for model import.")
    artifact = await import_model_archive_upload(
        name=name,
        base_model=baseModel,
        peft_method=peftMethod,
        lora_rank=loraRank,
        archive=archive,
        user=user,
    )
    return {"model": artifact}


@app.get("/api/models/{model_id}/download")
def download_model(model_id: str, user: dict[str, Any] = Depends(get_current_user)) -> Response:
    artifact = model_artifact_by_id(model_id, user["id"])
    if artifact.get("storageProvider") != "azure_blob":
        raise HTTPException(status_code=404, detail="This model artifact is not available for download.")
    payload = model_storage.download_model_archive_bytes(artifact)
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slugify(artifact["name"])}.zip"'},
    )


@app.delete("/api/models/{model_id}")
def remove_model(model_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    delete_model_artifact(model_id, user)
    return {"status": "deleted"}


@app.post("/api/datasets/upload")
def upload_dataset(payload: DatasetUploadPayload, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    dataset = create_uploaded_dataset(payload, user)
    return {"dataset": dataset}


@app.post("/api/datasets/generate")
def generate_dataset(
    payload: DatasetGeneratePayload,
    user: dict[str, Any] = Depends(get_current_user),
    api_key: str | None = Depends(request_openrouter_key),
) -> dict[str, Any]:
    job = start_dataset_generation_job(payload, user, api_key)
    return {"job": job}


@app.post("/api/datasets/{dataset_id}/ingest-pgvector")
def ingest_dataset_collection(
    dataset_id: str,
    payload: DatasetVectorIngestPayload,
    user: dict[str, Any] = Depends(get_current_user),
    api_key: str | None = Depends(request_openrouter_key),
) -> dict[str, Any]:
    job = start_vector_ingestion_job(dataset_id, payload, user, api_key)
    return {"job": job}


@app.get("/api/datasets/{dataset_id}/download")
def download_dataset(dataset_id: str, user: dict[str, Any] = Depends(get_current_user)) -> Response:
    dataset = dataset_by_id(dataset_id, user)
    stored_file_name = dataset.get("storedFileName") or Path(dataset["path"]).name
    payload = dataset_storage.download_dataset_artifact_bytes(dataset)
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{stored_file_name}"'},
    )


@app.delete("/api/datasets/{dataset_id}")
def remove_dataset(dataset_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    delete_uploaded_dataset(dataset_id, user)
    return {"status": "deleted"}


@app.get("/api/run-bundles")
def get_run_bundles(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"bundles": list_bundles(user["id"])}


@app.post("/api/run-bundles")
def create_run_bundle(payload: RunBundlePayload, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    bundle = create_bundle_manifest(payload, user)
    return {"bundle": bundle}


@app.get("/api/run-bundles/{bundle_id}")
def get_run_bundle(bundle_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    bundle, _bundle_dir = bundle_by_id(bundle_id, user["id"])
    return {"bundle": bundle}


@app.get("/api/run-bundles/{bundle_id}/download")
def download_run_bundle(bundle_id: str, user: dict[str, Any] = Depends(get_current_user)) -> Response:
    bundle, _bundle_dir = bundle_by_id(bundle_id, user["id"])
    if bundle.get("storageProvider") == "supabase":
        payload = bundle_storage.download_bundle_archive_bytes(bundle)
        file_name = f"{slugify(bundle['runName'])}.zip"
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
        )

    raise HTTPException(status_code=404, detail="This run bundle is not available for download.")


@app.delete("/api/run-bundles/{bundle_id}")
def remove_run_bundle(bundle_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    delete_run_bundle(bundle_id, user)
    return {"status": "deleted"}


@app.get("/api/jobs")
def get_jobs(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"jobs": list_jobs(user["id"])}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"job": job_for_client(get_job_manifest(job_id, user))}


@app.delete("/api/jobs/{job_id}")
def remove_job(job_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    delete_job_record(job_id, user)
    return {"status": "deleted"}


@app.post("/api/evaluation/jobs")
def create_evaluation_job(
    payload: EvaluationJobPayload,
    user: dict[str, Any] = Depends(get_current_user),
    api_key: str | None = Depends(request_openrouter_key),
) -> dict[str, Any]:
    job = start_evaluation_job(payload, user, api_key)
    return {"job": job}


@app.post("/api/evaluation/colab-kit")
def download_colab_kit(
    payload: ColabKitPayload,
    user: dict[str, Any] = Depends(get_current_user),
    api_key: str | None = Depends(request_openrouter_key),
) -> Response:
    file_name, archive = build_colab_kit(payload, user, api_key)
    return Response(
        content=archive,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
    )


@app.post("/api/openrouter/key-status")
def openrouter_key_status(
    user: dict[str, Any] = Depends(get_current_user),
    api_key: str | None = Depends(request_openrouter_key),
) -> dict[str, Any]:
    """Check a visitor's key with OpenRouter. The key itself is never returned or stored."""
    import requests

    if not api_key:
        raise HTTPException(status_code=400, detail="Paste an OpenRouter key first.")
    try:
        response = requests.get(
            f"{credentials.OPENROUTER_API_BASE}/key",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="DALTP couldn't reach OpenRouter to check the key. Try again in a minute.") from exc
    if response.status_code in {401, 403}:
        return {"valid": False, "message": "OpenRouter doesn't recognise this key."}
    if not response.ok:
        raise HTTPException(status_code=502, detail="OpenRouter didn't answer the key check. Try again in a minute.")
    data = (response.json() or {}).get("data") or {}

    def number(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    return {
        "valid": True,
        "label": str(data.get("label") or "")[:80] or None,
        "usage": number(data.get("usage")),
        "limit": number(data.get("limit")),
        "limitRemaining": number(data.get("limit_remaining")),
        "isFreeTier": bool(data.get("is_free_tier")),
    }
