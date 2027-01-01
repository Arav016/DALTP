"""Score prediction files against a benchmark.

ROUGE-L and Fact Coverage always run here (they are light). BERTScore needs a
large encoder model, so where it runs is a choice (--bertscore-backend):

* local  - on this machine with bert-score/transformers (the original setup);
* modal  - on DALTP's Modal CPU worker (backend/evaluation/modal_bertscore.py),
           one request for all systems, authenticated with a Modal proxy token;
* paused - skipped because this month's BERTScore budget is used up;
* off    - skipped.

Skipped or failed BERTScore never fails the run: the other two metrics are
still written, and "BERTScore Status" says what happened.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from rouge_score import rouge_scorer


BERTSCORE_MAX_TOKENS = 510
BERTSCORE_FALLBACK_MODELS = ["roberta-large", "distilroberta-base"]
BERTSCORE_BACKENDS = ("local", "modal", "paused", "off")
# Texts sent to the remote worker are cut to this many characters first (the
# worker then truncates to 510 tokens, which is about 2,000 characters).
REMOTE_MAX_CHARS = 4000
REMOTE_MAX_PAIRS = 800


def load_jsonl(path):
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    records = []
    with file_path.open("r", encoding="utf-8") as file_handle:
        for line_number, line in enumerate(file_handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {file_path}:{line_number}: {exc}") from exc
    return records


def normalize_text(text):
    return " ".join(str(text or "").split()).strip()


def truncate_with_tokenizer(texts, model_name, max_tokens=BERTSCORE_MAX_TOKENS):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    truncated = []
    for text in texts:
        normalized = normalize_text(text)
        token_ids = tokenizer.encode(
            normalized,
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
        )
        if not token_ids:
            truncated.append("")
            continue
        truncated.append(tokenizer.decode(token_ids, skip_special_tokens=True).strip())
    return truncated


def bertscore_model_candidates(primary_model):
    candidates = []
    for model_name in [primary_model, *BERTSCORE_FALLBACK_MODELS]:
        if model_name and model_name not in candidates:
            candidates.append(model_name)
    return candidates


def split_units(text):
    normalized = str(text or "").replace("\r", "\n")
    lines = [line.strip(" -*\t") for line in normalized.splitlines()]
    bullet_units = [line for line in lines if line]
    if len(bullet_units) > 1:
        return bullet_units

    sentence_units = [
        unit.strip()
        for unit in re.split(r"(?<=[.!?])\s+|\n+", normalized)
        if unit.strip()
    ]
    return sentence_units or ([normalize_text(text)] if normalize_text(text) else [])


def fact_coverage_score(reference, prediction, scorer, match_threshold):
    ref_units = split_units(reference)
    pred_units = split_units(prediction)
    if not ref_units or not pred_units:
        return 0.0

    covered = 0
    prediction_text = normalize_text(prediction)
    for ref_unit in ref_units:
        best = 0.0
        for pred_unit in pred_units:
            rouge = scorer.score(ref_unit, pred_unit)["rougeL"]
            best = max(best, rouge.recall, rouge.fmeasure)

        if best < match_threshold and prediction_text:
            rouge = scorer.score(ref_unit, prediction_text)["rougeL"]
            best = max(best, rouge.recall, rouge.fmeasure)

        if best >= match_threshold:
            covered += 1

    return covered / len(ref_units)


def build_benchmark_map(records):
    benchmark = {}
    for index, record in enumerate(records):
        sample_id = record.get("id") or record.get("sample_id") or record.get("question_id") or f"sample_{index}"
        question = normalize_text(record.get("question", ""))
        reference = normalize_text(
            record.get("reference")
            or record.get("reference_answer")
            or record.get("ground_truth")
            or record.get("answer")
        )
        if not reference:
            raise ValueError(f"Benchmark sample '{sample_id}' is missing a reference answer.")
        benchmark[sample_id] = {
            "id": sample_id,
            "question": question,
            "reference": reference,
            "metadata": {
                key: value
                for key, value in record.items()
                if key not in {"id", "sample_id", "question_id", "question", "reference", "reference_answer", "ground_truth", "answer"}
            },
        }
    return benchmark


def build_prediction_map(records):
    predictions = {}
    for index, record in enumerate(records):
        sample_id = record.get("id") or record.get("sample_id") or record.get("question_id") or f"sample_{index}"
        prediction = normalize_text(
            record.get("prediction")
            or record.get("response")
            or record.get("answer")
            or record.get("output")
        )
        predictions[sample_id] = prediction
    return predictions


def local_bertscore(predictions, references, primary_model, label):
    from bert_score import score as bertscore_score

    last_error = None
    for candidate_model in bertscore_model_candidates(primary_model):
        print(f"Running BERTScore for {label} on {len(predictions)} samples using {candidate_model}.", flush=True)
        try:
            _, _, bert_f1 = bertscore_score(
                truncate_with_tokenizer(predictions, candidate_model),
                truncate_with_tokenizer(references, candidate_model),
                lang="en",
                model_type=candidate_model,
                verbose=False,
                batch_size=4,
            )
            print(f"Finished BERTScore for {label} using {candidate_model}.", flush=True)
            return [float(value) for value in bert_f1], candidate_model
        except Exception as exc:
            last_error = exc
            print(f"BERTScore attempt failed for {label} using {candidate_model}: {type(exc).__name__}.", flush=True)
    error_name = type(last_error).__name__ if last_error else "unknown error"
    print(f"BERTScore unavailable for {label}: {error_name}. Continuing with ROUGE-L and Fact Coverage.", flush=True)
    return None, None


def remote_bertscore(predictions, references):
    """Score all pairs in one request to the Modal worker.

    Returns (values, model_name, wall_seconds). Needs DALTP_BERTSCORE_MODAL_URL
    and a Modal proxy token (DALTP_MODAL_PROXY_TOKEN_ID / _SECRET).
    """
    import requests

    # Values pasted into a host dashboard often pick up spaces or quotes.
    url = (os.getenv("DALTP_BERTSCORE_MODAL_URL") or "").strip().strip("'\"").rstrip("/")
    token_id = (os.getenv("DALTP_MODAL_PROXY_TOKEN_ID") or "").strip().strip("'\"")
    token_secret = (os.getenv("DALTP_MODAL_PROXY_TOKEN_SECRET") or "").strip().strip("'\"")
    if not url or not token_id or not token_secret:
        raise RuntimeError("The BERTScore worker is not configured.")
    if len(predictions) > REMOTE_MAX_PAIRS:
        raise RuntimeError(f"Too many samples for remote BERTScore ({len(predictions)} > {REMOTE_MAX_PAIRS}).")

    started = time.monotonic()
    response = requests.post(
        url,
        json={
            "candidates": [normalize_text(text)[:REMOTE_MAX_CHARS] for text in predictions],
            "references": [normalize_text(text)[:REMOTE_MAX_CHARS] for text in references],
        },
        headers={"Modal-Key": token_id, "Modal-Secret": token_secret},
        timeout=900,
    )
    wall_seconds = time.monotonic() - started
    response.raise_for_status()
    payload = response.json()
    values = payload.get("f1")
    if not isinstance(values, list) or len(values) != len(predictions):
        raise RuntimeError("The BERTScore worker returned an unexpected response.")
    return [float(value) for value in values], payload.get("model"), wall_seconds


def describe_remote_failure(exc):
    """A short reason for the job log. Never includes headers or tokens."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return f"HTTP {status}, the Modal proxy token was refused (check DALTP_MODAL_PROXY_TOKEN_ID and _SECRET)"
    if status == 404:
        return "HTTP 404, no worker at DALTP_BERTSCORE_MODAL_URL"
    if status:
        return f"HTTP {status}"
    return type(exc).__name__


def compute_bertscores(system_pairs, backend, primary_model):
    """BERTScore for every system.

    system_pairs: {system_name: (predictions, references)}.
    Returns ({system_name: {"values", "status", "model"}}, usage).
    """
    results = {}
    usage = {"backend": backend, "calls": 0, "wall_seconds": 0.0}

    if backend in {"paused", "off"}:
        for system_name in system_pairs:
            results[system_name] = {"values": None, "status": backend, "model": None}
        if backend == "paused":
            print("BERTScore is paused for this month. Continuing with ROUGE-L and Fact Coverage.", flush=True)
        return results, usage

    if backend == "local":
        for system_name, (predictions, references) in system_pairs.items():
            values, model_name = local_bertscore(predictions, references, primary_model, system_name)
            results[system_name] = {
                "values": values,
                "status": "available" if values is not None else "unavailable",
                "model": model_name,
            }
        return results, usage

    if backend == "modal":
        all_predictions = []
        all_references = []
        spans = {}
        for system_name, (predictions, references) in system_pairs.items():
            spans[system_name] = (len(all_predictions), len(all_predictions) + len(predictions))
            all_predictions.extend(predictions)
            all_references.extend(references)
        print(f"Running BERTScore on {len(all_predictions)} samples with the remote worker.", flush=True)
        try:
            values, model_name, wall_seconds = remote_bertscore(all_predictions, all_references)
            usage["calls"] = 1
            usage["wall_seconds"] = round(wall_seconds, 2)
            print(f"Finished BERTScore with the remote worker in {wall_seconds:.0f}s.", flush=True)
            for system_name, (begin, finish) in spans.items():
                results[system_name] = {"values": values[begin:finish], "status": "available", "model": model_name}
        except Exception as exc:
            # A request was attempted, so count it even though it failed.
            usage["calls"] = 1
            print(f"BERTScore unavailable from the remote worker: {describe_remote_failure(exc)}. Continuing with ROUGE-L and Fact Coverage.", flush=True)
            for system_name in system_pairs:
                results[system_name] = {"values": None, "status": "unavailable", "model": None}
        return results, usage

    raise ValueError(f"Unknown BERTScore backend: {backend}")


def ordered_system_pairs(prediction_map, benchmark_map, system_name):
    ordered_ids = [sample_id for sample_id in benchmark_map if sample_id in prediction_map]
    if not ordered_ids:
        raise ValueError(f"No overlapping sample ids found for system '{system_name}'.")
    references = [benchmark_map[sample_id]["reference"] for sample_id in ordered_ids]
    predictions = [prediction_map[sample_id] for sample_id in ordered_ids]
    return ordered_ids, predictions, references


def evaluate_system(system_name, prediction_map, benchmark_map, bertscore, fact_threshold):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    ordered_ids, _, _ = ordered_system_pairs(prediction_map, benchmark_map, system_name)
    bert_f1_values = bertscore["values"]
    bertscore_status = bertscore["status"]
    selected_bertscore_model = bertscore["model"]

    examples = []
    metric_totals = {
        "rouge_l": 0.0,
        "bertscore_f1": 0.0,
        "fact_coverage": 0.0,
    }

    for index, sample_id in enumerate(ordered_ids):
        reference = benchmark_map[sample_id]["reference"]
        prediction = prediction_map[sample_id]
        rouge_l = scorer.score(reference, prediction)["rougeL"].fmeasure
        fact_coverage = fact_coverage_score(reference, prediction, scorer, fact_threshold)
        bert_f1_value = bert_f1_values[index] if bert_f1_values is not None else None

        metric_totals["rouge_l"] += rouge_l
        if bert_f1_value is not None:
            metric_totals["bertscore_f1"] += bert_f1_value
        metric_totals["fact_coverage"] += fact_coverage

        examples.append(
            {
                "id": sample_id,
                "question": benchmark_map[sample_id]["question"],
                "reference": reference,
                "prediction": prediction,
                "metrics": {
                    "ROUGE-L": round(rouge_l, 4),
                    "BERTScore F1": round(bert_f1_value, 4) if bert_f1_value is not None else None,
                    "Fact Coverage": round(fact_coverage, 4),
                },
            }
        )

    count = len(ordered_ids)
    summary = {
        "samples_scored": count,
        "ROUGE-L": round(metric_totals["rouge_l"] / count, 4),
        "BERTScore F1": round(metric_totals["bertscore_f1"] / count, 4) if bert_f1_values is not None else None,
        "BERTScore Status": bertscore_status,
        "BERTScore Model": selected_bertscore_model,
        "Fact Coverage": round(metric_totals["fact_coverage"] / count, 4),
    }

    return {
        "system_name": system_name,
        "summary": summary,
        "examples": examples,
    }


def score_prediction_files(
    benchmark_path,
    prediction_files,
    output_dir,
    bertscore_model,
    fact_threshold,
    bertscore_backend="local",
):
    benchmark_map = build_benchmark_map(load_jsonl(benchmark_path))
    print(
        f"Scoring {len(prediction_files)} system(s) against {len(benchmark_map)} benchmark samples.",
        flush=True,
    )

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    prediction_maps = {
        system_name: build_prediction_map(load_jsonl(prediction_path))
        for system_name, prediction_path in prediction_files.items()
    }
    system_pairs = {}
    for system_name, prediction_map in prediction_maps.items():
        _, predictions, references = ordered_system_pairs(prediction_map, benchmark_map, system_name)
        system_pairs[system_name] = (predictions, references)
    bertscores, bertscore_usage = compute_bertscores(system_pairs, bertscore_backend, bertscore_model)

    summary = {}
    per_system_results = {}
    total_systems = len(prediction_files)
    for index, system_name in enumerate(prediction_files, start=1):
        print(f"Scoring system {index}/{total_systems}: {system_name}.", flush=True)
        result = evaluate_system(
            system_name=system_name,
            prediction_map=prediction_maps[system_name],
            benchmark_map=benchmark_map,
            bertscore=bertscores[system_name],
            fact_threshold=fact_threshold,
        )
        per_system_results[system_name] = result
        summary[system_name] = result["summary"]

        per_example_path = output_directory / f"{system_name}_per_example.jsonl"
        with per_example_path.open("w", encoding="utf-8") as file_handle:
            for example in result["examples"]:
                file_handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    combined_output_path = output_directory / "combined_model_outputs.jsonl"
    with combined_output_path.open("w", encoding="utf-8") as file_handle:
        for sample_id, benchmark in benchmark_map.items():
            record = {
                "id": sample_id,
                "question": benchmark["question"],
                "actual_answer": benchmark["reference"],
                "model_outputs": {},
            }
            for system_name, result in per_system_results.items():
                example_lookup = {example["id"]: example for example in result["examples"]}
                example = example_lookup.get(sample_id)
                if not example:
                    continue
                record["model_outputs"][system_name] = {
                    "prediction": example["prediction"],
                    "metrics": example["metrics"],
                }
            file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_payload = {
        "benchmark_size": len(benchmark_map),
        "systems": summary,
        "prediction_files": {system_name: str(path) for system_name, path in prediction_files.items()},
        "combined_output_file": str(combined_output_path),
        "bertscore": bertscore_usage,
    }
    summary_path = output_directory / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_payload


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare model prediction files against a benchmark and write per-example and combined reports."
    )
    parser.add_argument("--benchmark", required=True, help="JSONL benchmark file with id/question/reference fields.")
    parser.add_argument("--base-predictions", help="JSONL predictions from the base model.")
    parser.add_argument("--rag-predictions", help="JSONL predictions from the RAG model.")
    parser.add_argument("--fine-tuned-predictions", help="JSONL predictions from the fine-tuned model.")
    parser.add_argument("--fine-tuned-rag-predictions", help="JSONL predictions from the fine-tuned + RAG model.")
    parser.add_argument("--output-dir", required=True, help="Directory where evaluation files will be written.")
    parser.add_argument(
        "--bertscore-model",
        default="roberta-large",
        help="Encoder model used by BERTScore.",
    )
    parser.add_argument(
        "--bertscore-backend",
        choices=BERTSCORE_BACKENDS,
        default=os.getenv("DALTP_BERTSCORE_BACKEND") or "local",
        help="Where BERTScore runs: local, modal (remote worker), paused or off.",
    )
    parser.add_argument(
        "--fact-threshold",
        type=float,
        default=0.6,
        help="Minimum overlap threshold used when deciding whether a reference fact is covered.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prediction_files = {
        "base_model": args.base_predictions,
        "rag_model": args.rag_predictions,
        "fine_tuned_model": args.fine_tuned_predictions,
        "fine_tuned_rag_model": args.fine_tuned_rag_predictions,
    }
    prediction_files = {name: path for name, path in prediction_files.items() if path}
    if not prediction_files:
        raise ValueError("Provide at least one prediction file to score.")

    summary = score_prediction_files(
        benchmark_path=args.benchmark,
        prediction_files=prediction_files,
        output_dir=args.output_dir,
        bertscore_model=args.bertscore_model,
        fact_threshold=args.fact_threshold,
        bertscore_backend=args.bertscore_backend,
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote comparison outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
