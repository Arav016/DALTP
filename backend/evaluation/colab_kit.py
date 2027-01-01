"""The Colab kit for fine-tuned evaluation.

DALTP's public server has no GPU, so fine-tuned answers are generated on the
visitor's own free Colab GPU. The kit holds the exact prompts DALTP would have
sent to its GPU worker (with RAG context already looked up for Fine-tuned +
RAG), a script that answers them with the visitor's LoRA adapter, and a
notebook that walks through it. The visitor uploads the answers file back to
DALTP, which scores it next to the base and RAG answers.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from typing import Any

from backend.dataset.ingestion import embed_db, embeddings
from backend.evaluation.generate_predictions import build_messages, normalize_text, render_modal_prompt

EMBED_BATCH_SIZE = 64


def _retrieve_contexts(questions: list[str], collection_name: str, top_k: int) -> list[list[dict[str, Any]]]:
    vectors: list[list[float]] = []
    for start in range(0, len(questions), EMBED_BATCH_SIZE):
        vectors.extend(embeddings.generate_embeddings(questions[start : start + EMBED_BATCH_SIZE]))
    contexts = []
    for vector in vectors:
        chunks = []
        for result in embed_db.search(collection_name=collection_name, query_vector=vector, limit=top_k):
            payload = result.payload or {}
            text = normalize_text(payload.get("text", ""))
            if text:
                chunks.append(
                    {
                        "text": text,
                        "source": payload.get("source", ""),
                        "file_name": payload.get("file_name", ""),
                        "page": payload.get("page", ""),
                    }
                )
        contexts.append(chunks)
    return contexts


def build_prompts(
    samples: list[dict[str, Any]], modes: list[str], collection_name: str | None, top_k: int
) -> list[dict[str, Any]]:
    """One prompt record per (mode, benchmark question)."""
    records: list[dict[str, Any]] = []
    rag_contexts: list[list[dict[str, Any]]] = []
    if "fine_tuned_rag" in modes:
        if not collection_name:
            raise ValueError("Fine-tuned + RAG needs a corpus collection.")
        rag_contexts = _retrieve_contexts([sample["question"] for sample in samples], collection_name, top_k)

    for mode in modes:
        for index, sample in enumerate(samples):
            chunks = rag_contexts[index] if mode == "fine_tuned_rag" else []
            record = {
                "id": sample["id"],
                "mode": mode,
                "question": sample["question"],
                "prompt": render_modal_prompt(build_messages(sample["question"], chunks)),
            }
            if chunks:
                record["retrieved_context"] = chunks
            records.append(record)
    return records


GENERATE_SCRIPT = r'''"""Answer a DALTP Colab kit with your fine-tuned LoRA adapter.

Run on a GPU (in Colab: Runtime > Change runtime type > T4 GPU):

    python generate_answers.py --adapter /path/to/adapter

--adapter is a folder (or .zip) that contains adapter_config.json, such as the
training output folder /content/daltp_outputs/<run>, or a Hugging Face repo id.
Answers are written next to this script as answers_fine_tuned.jsonl and
answers_fine_tuned_rag.jsonl. If Colab disconnects, run it again: questions
that already have an answer are skipped.

Generation matches DALTP's own GPU worker: the base model in 4-bit (nf4), the
prompt fed as plain text, greedy decoding when temperature is 0.
"""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent


def find_adapter_dir(value):
    path = Path(value)
    if path.is_file() and path.suffix.lower() == ".zip":
        target = Path(tempfile.mkdtemp(prefix="daltp_adapter_"))
        with zipfile.ZipFile(path) as archive:
            archive.extractall(target)
        path = target
    if not path.exists():
        return value  # treat it as a Hugging Face repo id
    if (path / "adapter_config.json").exists():
        return str(path)
    matches = sorted(
        candidate.parent
        for candidate in path.rglob("adapter_config.json")
        if "__MACOSX" not in candidate.parts and "checkpoint-" not in str(candidate.parent.name)
    )
    if not matches:
        matches = sorted(candidate.parent for candidate in path.rglob("adapter_config.json"))
    if not matches:
        sys.exit(f"No adapter_config.json found under {path}. Point --adapter at the final LoRA output folder.")
    return str(matches[0])


def load_existing(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and "id" in record and isinstance(record.get("prediction"), str):
                done[str(record["id"])] = record
    return done


def main():
    parser = argparse.ArgumentParser(description="Answer a DALTP Colab kit with a fine-tuned LoRA adapter.")
    parser.add_argument("--adapter", required=True, help="Adapter folder, .zip, or Hugging Face repo id.")
    parser.add_argument("--base-model", default=None, help="Override the base model named in kit.json.")
    args = parser.parse_args()

    kit = json.loads((KIT_DIR / "kit.json").read_text(encoding="utf-8"))
    prompts = [json.loads(line) for line in (KIT_DIR / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    base_model = args.base_model or kit["base_model"]
    max_new_tokens = int(kit.get("max_new_tokens", 256))
    temperature = float(kit.get("temperature", 0.0))

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab choose Runtime > Change runtime type > T4 GPU, then run this again.")
    # T4 GPUs (compute capability 7.5) have no native bfloat16.
    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    adapter_dir = find_adapter_dir(args.adapter)
    print(f"Base model: {base_model}")
    print(f"Adapter: {adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto",
        torch_dtype=compute_dtype,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    outputs = {}
    existing = {}
    for mode in sorted({record["mode"] for record in prompts}):
        path = KIT_DIR / f"answers_{mode}.jsonl"
        existing[mode] = load_existing(path)
        outputs[mode] = path.open("a", encoding="utf-8")

    total = len(prompts)
    for index, record in enumerate(prompts, start=1):
        if str(record["id"]) in existing[record["mode"]]:
            continue
        inputs = tokenizer(record["prompt"], return_tensors="pt")
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **generation_kwargs)
        answer = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        outputs[record["mode"]].write(json.dumps({"id": record["id"], "prediction": answer, "mode": record["mode"]}, ensure_ascii=False) + "\n")
        outputs[record["mode"]].flush()
        if index % 5 == 0 or index == total:
            print(f"Answered {index}/{total}", flush=True)

    for handle in outputs.values():
        handle.close()
    for mode in outputs:
        print(f"Wrote {KIT_DIR / f'answers_{mode}.jsonl'}")


if __name__ == "__main__":
    main()
'''


README_TEXT = """DALTP Colab kit
================

This kit lets you score your fine-tuned model in DALTP without a paid GPU.
DALTP already wrote the prompts; you answer them with your LoRA adapter on a
free Colab GPU, then upload the answers back to DALTP.

Benchmark: {benchmark}
Questions: {question_count}
Modes: {modes}
Base model: {base_model}

1. Go to https://colab.research.google.com and choose File > Upload notebook.
   Pick DALTP_colab.ipynb from this kit.
2. Choose Runtime > Change runtime type > T4 GPU.
3. Run the cells in order. They ask you to upload this kit's zip and your
   adapter (or point at it in Google Drive), sign in to Hugging Face (Llama 3.1
   needs an access token from an account that accepted Meta's licence), and
   then write answers_fine_tuned.jsonl and/or answers_fine_tuned_rag.jsonl.
4. Back in DALTP, open Evaluation, choose the same benchmark dataset, pick
   Fine-tuned and/or Fine-tuned + RAG, and upload those answer files.

Running it yourself instead of the notebook:
  pip install -U transformers peft accelerate bitsandbytes
  python generate_answers.py --adapter /path/to/adapter

Files
  prompts.jsonl        the prompts, one per line (id, mode, question, prompt)
  kit.json             the generation settings DALTP used for this kit
  generate_answers.py  answers the prompts with your adapter
  DALTP_colab.ipynb    the same steps as a Colab notebook
"""


def _notebook(question_count: int) -> dict[str, Any]:
    def markdown(text: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": text}

    def code(text: str) -> dict[str, Any]:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}

    cells = [
        markdown(
            "# DALTP fine-tuned answers\n\n"
            f"Answers {question_count} DALTP prompts with your LoRA adapter. "
            "Use a GPU runtime (Runtime > Change runtime type > T4 GPU), then run the cells in order."
        ),
        code("!pip -q install -U transformers peft accelerate bitsandbytes"),
        markdown("## 1. Upload the kit\nChoose the `daltp-colab-kit-....zip` you downloaded from DALTP."),
        code(
            "from google.colab import files\n"
            "import zipfile, pathlib\n"
            "uploaded = files.upload()\n"
            "kit_zip = next(name for name in uploaded if name.endswith('.zip'))\n"
            "KIT_DIR = pathlib.Path('/content/daltp_kit')\n"
            "KIT_DIR.mkdir(exist_ok=True)\n"
            "zipfile.ZipFile(kit_zip).extractall(KIT_DIR)\n"
            "print(sorted(path.name for path in KIT_DIR.iterdir()))"
        ),
        markdown(
            "## 2. Your adapter\n"
            "Either set `ADAPTER` to a folder that holds `adapter_config.json` (for example your training output in Google Drive), "
            "or leave it empty and upload a .zip of the adapter folder."
        ),
        code(
            "ADAPTER = ''  # e.g. '/content/drive/MyDrive/daltp_outputs/my-run'\n"
            "if ADAPTER.startswith('/content/drive'):\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "if not ADAPTER:\n"
            "    adapter_upload = files.upload()\n"
            "    ADAPTER = '/content/' + next(iter(adapter_upload))\n"
            "print('Adapter:', ADAPTER)"
        ),
        markdown("## 3. Sign in to Hugging Face\nLlama 3.1 is gated: use a token from an account that accepted Meta's licence."),
        code("from huggingface_hub import login\nlogin()"),
        markdown("## 4. Generate the answers\nIf Colab disconnects, run this cell again: answered questions are skipped."),
        code("!python /content/daltp_kit/generate_answers.py --adapter \"$ADAPTER\""),
        markdown("## 5. Download the answers\nUpload these files in DALTP's Evaluation screen."),
        code(
            "for path in sorted(KIT_DIR.glob('answers_*.jsonl')):\n"
            "    files.download(str(path))"
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def build_archive(
    *,
    prompts: list[dict[str, Any]],
    benchmark_name: str,
    base_model: str,
    max_new_tokens: int,
    temperature: float,
) -> bytes:
    modes = sorted({record["mode"] for record in prompts})
    question_count = len({str(record["id"]) for record in prompts})
    kit = {
        "benchmark": benchmark_name,
        "base_model": base_model,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "modes": modes,
        "question_count": question_count,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("prompts.jsonl", "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in prompts))
        archive.writestr("kit.json", json.dumps(kit, indent=2))
        archive.writestr("generate_answers.py", GENERATE_SCRIPT)
        archive.writestr("DALTP_colab.ipynb", json.dumps(_notebook(question_count), indent=1))
        archive.writestr(
            "README.txt",
            README_TEXT.format(
                benchmark=benchmark_name,
                question_count=question_count,
                modes=", ".join("Fine-tuned + RAG" if mode == "fine_tuned_rag" else "Fine-tuned" for mode in modes),
                base_model=base_model,
            ),
        )
    return buffer.getvalue()
