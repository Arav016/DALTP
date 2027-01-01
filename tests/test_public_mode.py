"""Tests for DALTP's public mode: visitor keys, Colab answers, BERTScore budget.

Run from the repo root:  python -m unittest discover -s tests
No network, database or GPU is used; those parts are faked.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("DALTP_API_SERVER", "1")

from fastapi import HTTPException  # noqa: E402

from backend import credentials  # noqa: E402
from backend.api import app as api  # noqa: E402
from backend.evaluation import colab_kit, compare_model_outputs, generate_predictions  # noqa: E402

KEY_A = "sk-or-v1-" + "a" * 64
KEY_B = "sk-or-v1-" + "b" * 64


def upload(text: str) -> api.DatasetUploadFile:
    return api.DatasetUploadFile(name="answers.jsonl", content=base64.b64encode(text.encode("utf-8")).decode("ascii"))


class CredentialsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = mock.patch.dict(os.environ, {"DALTP_API_SERVER": "1"}, clear=False)
        self.env.start()
        os.environ.pop("DALTP_SERVER_OPENROUTER_KEY_FALLBACK", None)
        os.environ.pop(credentials.CHILD_ENV_NAME, None)

    def tearDown(self) -> None:
        self.env.stop()

    def test_only_openrouter_shaped_keys_are_accepted(self) -> None:
        self.assertEqual(credentials.normalize_key(f"  {KEY_A}  "), KEY_A)
        for bad in ["", "sk-ant-abc", "sk-or-short", KEY_A + "\r\nX-Evil: 1", "Bearer " + KEY_A, "sk-or-" + "x" * 300]:
            self.assertIsNone(credentials.normalize_key(bad), bad)

    def test_server_key_is_not_used_inside_the_api_by_default(self) -> None:
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": KEY_B}):
            self.assertIsNone(credentials.openrouter_key())
            with mock.patch.dict(os.environ, {"DALTP_SERVER_OPENROUTER_KEY_FALLBACK": "1"}):
                self.assertEqual(credentials.openrouter_key(), KEY_B)

    def test_command_line_scripts_still_use_the_env_key(self) -> None:
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": KEY_B}):
            os.environ.pop("DALTP_API_SERVER")
            self.assertEqual(credentials.openrouter_key(), KEY_B)

    def test_child_env_carries_only_the_job_key(self) -> None:
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": KEY_B}):
            with credentials.use_openrouter_key(KEY_A):
                env = credentials.child_env()
            self.assertEqual(env[credentials.CHILD_ENV_NAME], KEY_A)
            self.assertNotIn("OPENROUTER_API_KEY", env)
            self.assertNotIn(credentials.CHILD_ENV_NAME, credentials.child_env())

    def test_missing_key_raises_a_clear_error(self) -> None:
        with self.assertRaises(credentials.MissingOpenRouterKey):
            credentials.require_openrouter_key()

    def test_redact_removes_current_and_key_shaped_text(self) -> None:
        with credentials.use_openrouter_key(KEY_A):
            text = credentials.redact(f"auth failed for {KEY_A}; other {KEY_B}")
        self.assertNotIn(KEY_A, text)
        self.assertNotIn(KEY_B, text)
        self.assertIn("[redacted key]", text)

    def test_job_threads_never_see_each_others_keys(self) -> None:
        seen: dict[str, list[str | None]] = {"a": [], "b": []}
        barrier = threading.Barrier(2)
        done = threading.Event()
        finished = []

        def runner_for(name):
            def runner(job_ref):
                barrier.wait(timeout=5)
                for _ in range(50):
                    seen[name].append(credentials.openrouter_key())
                finished.append(name)
                if len(finished) == 2:
                    done.set()

            return runner

        api.start_background_job({"id": "a", "ownerId": "u"}, runner_for("a"), KEY_A)
        api.start_background_job({"id": "b", "ownerId": "u"}, runner_for("b"), KEY_B)
        self.assertTrue(done.wait(timeout=10))
        self.assertEqual(set(seen["a"]), {KEY_A})
        self.assertEqual(set(seen["b"]), {KEY_B})
        self.assertIsNone(credentials.openrouter_key())


class RequestKeyTests(unittest.TestCase):
    def test_missing_header_is_none(self) -> None:
        self.assertIsNone(api.request_openrouter_key(None))
        self.assertIsNone(api.request_openrouter_key("   "))

    def test_malformed_header_is_rejected(self) -> None:
        with self.assertRaises(HTTPException) as caught:
            api.request_openrouter_key("not-a-key")
        self.assertEqual(caught.exception.status_code, 400)

    def test_ai_steps_need_a_key(self) -> None:
        with mock.patch.dict(os.environ, {"DALTP_API_SERVER": "1"}):
            os.environ.pop("DALTP_SERVER_OPENROUTER_KEY_FALLBACK", None)
            with self.assertRaises(HTTPException):
                api.require_ai_key(None)
            api.require_ai_key(KEY_A)

    def test_job_logs_and_errors_are_redacted_before_storage(self) -> None:
        with mock.patch.object(api.db_store, "append_job_log") as append, credentials.use_openrouter_key(KEY_A):
            api.append_job_log({"id": "j", "ownerId": "u"}, f"Traceback ... key={KEY_A}\n")
        self.assertNotIn(KEY_A, append.call_args.args[2])


class UploadedPredictionTests(unittest.TestCase):
    samples = [{"id": "q1", "question": "What?"}, {"id": 2, "question": "Why?"}]

    def test_valid_file(self) -> None:
        parsed = api.parse_uploaded_predictions(upload('{"id": "q1", "prediction": "A"}\n\n{"id": 2, "prediction": "B"}\n'), "Fine-tuned")
        self.assertEqual(parsed, {"q1": "A", "2": "B"})

    def test_bad_files_are_rejected(self) -> None:
        for text in [
            "not json",
            '{"prediction": "A"}',
            '{"id": "q1"}',
            '{"id": "q1", "prediction": "A"}\n{"id": "q1", "prediction": "B"}',
            "[1, 2]",
            "",
        ]:
            with self.assertRaises(HTTPException, msg=text):
                api.parse_uploaded_predictions(upload(text), "Fine-tuned")

    def test_missing_answers_fail_with_a_clear_message(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "out.jsonl"
            with self.assertRaises(RuntimeError) as caught:
                api.write_uploaded_predictions(self.samples, {"q1": "A"}, "fine_tuned", output)
            self.assertIn("missing answers for 1 of 2", str(caught.exception))
            api.write_uploaded_predictions(self.samples, {"q1": "A", "2": "B"}, "fine_tuned", output)
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["id"] for record in records], ["q1", 2])
            self.assertEqual(records[1]["system_name"], "fine_tuned_model")


class BertscoreBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = mock.patch.dict(
            os.environ,
            {
                "DALTP_BERTSCORE_BACKEND": "modal",
                "DALTP_BERTSCORE_MODAL_URL": "https://example.modal.run",
                "DALTP_MODAL_PROXY_TOKEN_ID": "wk-x",
                "DALTP_MODAL_PROXY_TOKEN_SECRET": "ws-y",
            },
        )
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()

    def test_reserves_within_cap(self) -> None:
        with mock.patch.object(api.db_store, "reserve_usage", return_value=True) as reserve:
            backend, reserved = api.plan_bertscore(100)
        self.assertEqual(backend, "modal")
        self.assertAlmostEqual(reserved, api.estimate_bertscore_usd(100))
        self.assertEqual(reserve.call_args.args[3], api.BERTSCORE_MONTHLY_CAP_USD)

    def test_pauses_when_over_cap_or_when_the_ledger_is_down(self) -> None:
        with mock.patch.object(api.db_store, "reserve_usage", return_value=False):
            self.assertEqual(api.plan_bertscore(100), ("paused", 0.0))
        with mock.patch.object(api.db_store, "reserve_usage", side_effect=RuntimeError("db down")):
            self.assertEqual(api.plan_bertscore(100), ("paused", 0.0))

    def test_off_without_worker_config(self) -> None:
        os.environ.pop("DALTP_MODAL_PROXY_TOKEN_SECRET")
        self.assertEqual(api.plan_bertscore(10), ("off", 0.0))

    def test_settle_replaces_the_reservation_with_the_measured_cost(self) -> None:
        with mock.patch.object(api.db_store, "adjust_usage") as adjust:
            api.settle_bertscore(0.01, {"calls": 1, "wall_seconds": 60})
        expected = (60 + api.MODAL_IDLE_SECONDS) * api.MODAL_USD_PER_SECOND - 0.01
        self.assertAlmostEqual(adjust.call_args.args[2], expected)
        with mock.patch.object(api.db_store, "adjust_usage") as adjust:
            api.settle_bertscore(0.01, {"calls": 0})
        adjust.assert_not_called()


class CollectionTests(unittest.TestCase):
    def test_accounts_get_separate_collections(self) -> None:
        a = api.scoped_collection_key({"id": "user-a"}, "Legal corpus")
        b = api.scoped_collection_key({"id": "user-b"}, "Legal corpus")
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith(api.collection_prefix({"id": "user-a"})))
        self.assertFalse(b.startswith(api.collection_prefix({"id": "user-a"})))

    def test_legacy_datasets_keep_their_collection(self) -> None:
        self.assertEqual(api.dataset_collection_key({"vectorStore": {"collectionName": "old"}}), "old")
        self.assertEqual(api.dataset_collection_key({"vectorStore": {"collectionName": "old", "collectionKey": "new"}}), "new")

    def test_point_ids_depend_on_the_collection(self) -> None:
        from backend.dataset.ingestion import embed_db

        chunk = {"source": "a.pdf", "page": 1, "text": "same text"}
        self.assertNotEqual(embed_db.build_point_id(chunk, "c1"), embed_db.build_point_id(chunk, "c2"))


class ScoringTests(unittest.TestCase):
    def write_jsonl(self, path: Path, records: list[dict]) -> Path:
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    def test_paused_bertscore_still_scores_the_other_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            benchmark = self.write_jsonl(root / "b.jsonl", [{"id": "1", "question": "Q", "reference": "The cat sat."}])
            preds = self.write_jsonl(root / "p.jsonl", [{"id": "1", "prediction": "The cat sat."}])
            summary = compare_model_outputs.score_prediction_files(
                benchmark_path=benchmark,
                prediction_files={"base_model": preds},
                output_dir=root / "scored",
                bertscore_model="roberta-large",
                fact_threshold=0.6,
                bertscore_backend="paused",
            )
        system = summary["systems"]["base_model"]
        self.assertEqual(system["BERTScore Status"], "paused")
        self.assertIsNone(system["BERTScore F1"])
        self.assertEqual(system["ROUGE-L"], 1.0)
        self.assertEqual(summary["bertscore"]["calls"], 0)
        self.assertNotIn("torch", sys.modules)

    def test_remote_bertscore_sends_one_request_for_all_systems(self) -> None:
        class FakeResponse:
            def __init__(self, count):
                self.count = count

            def raise_for_status(self):
                return None

            def json(self):
                return {"f1": [0.5 + index / 10 for index in range(self.count)], "model": "roberta-large"}

        calls = []

        def fake_post(url, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            return FakeResponse(len(json["candidates"]))

        env = {
            "DALTP_BERTSCORE_MODAL_URL": "https://example.modal.run",
            "DALTP_MODAL_PROXY_TOKEN_ID": "wk-x",
            "DALTP_MODAL_PROXY_TOKEN_SECRET": "ws-y",
        }
        with mock.patch.dict(os.environ, env), mock.patch("requests.post", side_effect=fake_post):
            results, usage = compare_model_outputs.compute_bertscores(
                {"base_model": (["a", "b"], ["x", "y"]), "rag_model": (["c"], ["z"])}, "modal", "roberta-large"
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][2], {"Modal-Key": "wk-x", "Modal-Secret": "ws-y"})
        self.assertEqual(results["base_model"]["values"], [0.5, 0.6])
        self.assertEqual(results["rag_model"]["values"], [0.7])
        self.assertEqual(usage["calls"], 1)

    def test_remote_failure_is_unavailable_not_fatal(self) -> None:
        with mock.patch.dict(os.environ, {"DALTP_BERTSCORE_MODAL_URL": ""}):
            results, usage = compare_model_outputs.compute_bertscores({"base_model": (["a"], ["b"])}, "modal", "roberta-large")
        self.assertEqual(results["base_model"]["status"], "unavailable")


class ColabKitTests(unittest.TestCase):
    def test_kit_contains_prompts_script_and_notebook(self) -> None:
        samples = [{"id": "q1", "question": "What is clause 4?"}, {"id": "q2", "question": "Who signs?"}]
        prompts = colab_kit.build_prompts(samples, ["fine_tuned"], None, 3)
        self.assertEqual(len(prompts), 2)
        self.assertIn("User request:\nWhat is clause 4?", prompts[0]["prompt"])
        archive = colab_kit.build_archive(
            prompts=prompts, benchmark_name="Bench", base_model="meta-llama/Meta-Llama-3.1-8B-Instruct", max_new_tokens=256, temperature=0.0
        )
        with zipfile.ZipFile(io.BytesIO(archive)) as kit:
            names = set(kit.namelist())
            self.assertTrue({"prompts.jsonl", "kit.json", "generate_answers.py", "DALTP_colab.ipynb", "README.txt"} <= names)
            json.loads(kit.read("DALTP_colab.ipynb"))
            compile(kit.read("generate_answers.py").decode("utf-8"), "generate_answers.py", "exec")
            self.assertEqual(json.loads(kit.read("kit.json"))["question_count"], 2)

    def test_rag_prompts_use_retrieved_context(self) -> None:
        samples = [{"id": "q1", "question": "What is clause 4?"}]

        class Result:
            payload = {"text": "Clause 4 covers payment.", "source": "c.pdf", "file_name": "c.pdf", "page": 2}

        with mock.patch.object(colab_kit.embeddings, "generate_embeddings", return_value=[[0.1, 0.2]]), mock.patch.object(
            colab_kit.embed_db, "search", return_value=[Result()]
        ):
            prompts = colab_kit.build_prompts(samples, ["fine_tuned_rag"], "ukey--corpus", 3)
        self.assertIn("Clause 4 covers payment.", prompts[0]["prompt"])
        self.assertEqual(prompts[0]["retrieved_context"][0]["page"], 2)

    def test_kit_prompts_match_what_the_gpu_worker_got(self) -> None:
        messages = generate_predictions.build_messages("Q?", [])
        prompt = colab_kit.build_prompts([{"id": "1", "question": "Q?"}], ["fine_tuned"], None, 3)[0]["prompt"]
        self.assertEqual(prompt, generate_predictions.render_modal_prompt(messages))


if __name__ == "__main__":
    unittest.main()


class ApiEndpointTests(unittest.TestCase):
    """Endpoint checks with the database and storage faked."""

    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        self.user = {"id": "user-test", "name": "Test", "email": "t@example.com"}
        api.app.dependency_overrides[api.get_current_user] = lambda: self.user
        self.client = TestClient(api.app)  # no "with": startup (database) does not run
        self.benchmark = {"id": "bench-1", "name": "Bench", "kind": "benchmark", "vectorStore": None}

    def tearDown(self) -> None:
        api.app.dependency_overrides.clear()

    def fake_copy(self, dataset, path):
        Path(path).write_text(
            '{"id": "q1", "question": "What is clause 4?", "reference": "Payment."}\n'
            '{"id": "q2", "question": "Who signs?", "reference": "Both parties."}\n',
            encoding="utf-8",
        )

    def test_colab_kit_download(self) -> None:
        with mock.patch.object(api, "dataset_by_id", return_value=self.benchmark), mock.patch.object(
            api.dataset_storage, "copy_dataset_artifact_to_path", side_effect=self.fake_copy
        ):
            response = self.client.post("/api/evaluation/colab-kit", json={"benchmarkDatasetId": "bench-1", "modes": ["fine_tuned"]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(response.content)) as kit:
            prompts = [json.loads(line) for line in kit.read("prompts.jsonl").decode("utf-8").splitlines()]
        self.assertEqual([prompt["id"] for prompt in prompts], ["q1", "q2"])

    def test_rag_kit_needs_a_key(self) -> None:
        corpus = {"id": "c1", "name": "Corpus", "kind": "corpus", "vectorStore": {"collectionKey": "ukey--c"}}
        with mock.patch.object(api, "dataset_by_id", side_effect=[self.benchmark, corpus]), mock.patch.dict(os.environ, {"DALTP_API_SERVER": "1"}):
            os.environ.pop("DALTP_SERVER_OPENROUTER_KEY_FALLBACK", None)
            response = self.client.post(
                "/api/evaluation/colab-kit",
                json={"benchmarkDatasetId": "bench-1", "corpusDatasetId": "c1", "modes": ["fine_tuned_rag"]},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("OpenRouter key", response.json()["detail"])

    def test_malformed_key_header_is_rejected(self) -> None:
        response = self.client.post("/api/openrouter/key-status", headers={"X-OpenRouter-Key": "hello"})
        self.assertEqual(response.status_code, 400)

    def test_key_status_never_echoes_the_key(self) -> None:
        class FakeResponse:
            status_code = 200
            ok = True

            def json(self):
                return {"data": {"label": "sk-or-v1-abc...xyz", "usage": 0.12, "limit": 5, "limit_remaining": 4.88}}

        with mock.patch("requests.get", return_value=FakeResponse()) as get:
            response = self.client.post("/api/openrouter/key-status", headers={"X-OpenRouter-Key": KEY_A})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(KEY_A, response.text)
        self.assertEqual(response.json()["limitRemaining"], 4.88)
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], f"Bearer {KEY_A}")

    def test_base_evaluation_without_a_key_is_refused_before_any_job(self) -> None:
        with mock.patch.object(api, "dataset_by_id", return_value=self.benchmark), mock.patch.object(
            api, "evaluation_run_name_exists", return_value=False
        ), mock.patch.object(api, "list_runs_for_user", return_value=[]), mock.patch.object(api, "create_job") as create_job, mock.patch.dict(
            os.environ, {"DALTP_API_SERVER": "1"}
        ):
            os.environ.pop("DALTP_SERVER_OPENROUTER_KEY_FALLBACK", None)
            response = self.client.post(
                "/api/evaluation/jobs",
                json={"runName": "trial", "benchmarkDatasetId": "bench-1", "runBase": True, "runRag": False, "runFineTuned": False, "runFineTunedRag": False},
            )
        self.assertEqual(response.status_code, 400)
        create_job.assert_not_called()

    def test_fine_tuned_needs_an_answers_file(self) -> None:
        with mock.patch.object(api, "dataset_by_id", return_value=self.benchmark):
            response = self.client.post(
                "/api/evaluation/jobs",
                json={"runName": "trial", "benchmarkDatasetId": "bench-1", "runBase": False, "runRag": False, "runFineTuned": True, "runFineTunedRag": False},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Colab kit", response.json()["detail"])

    def test_oversized_requests_are_refused(self) -> None:
        response = self.client.post(
            "/api/datasets/upload",
            content=b"{}",
            headers={"content-length": str(api.MAX_REQUEST_MB * 1024 * 1024 + 1), "content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 413)

    def test_sign_up_is_rate_limited(self) -> None:
        limiter = api.SlidingWindowLimiter(limit=2, window_seconds=60)
        self.assertTrue(limiter.allow("1.2.3.4"))
        self.assertTrue(limiter.allow("1.2.3.4"))
        self.assertFalse(limiter.allow("1.2.3.4"))
        self.assertTrue(limiter.allow("5.6.7.8"))


class RemoteFailureMessageTests(unittest.TestCase):
    def test_status_codes_are_named_without_secrets(self) -> None:
        import requests
        from backend.evaluation import compare_model_outputs as cmo

        response = requests.Response()
        response.status_code = 401
        message = cmo.describe_remote_failure(requests.HTTPError(response=response))
        self.assertIn("401", message)
        self.assertIn("proxy token", message)
        response.status_code = 404
        self.assertIn("404", cmo.describe_remote_failure(requests.HTTPError(response=response)))
        self.assertEqual(cmo.describe_remote_failure(TimeoutError()), "TimeoutError")
