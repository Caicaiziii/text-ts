"""Exercise the controller, frozen inputs and job receipts without model assets."""
import json
import subprocess
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.common import DATA, ROOT, fingerprint, load_json, sha256, write
from research.controller import Controller
from research.job import ask
from research.protocol import external_scores, history_case, score
from research.queue import Queue
from research.repository import export, record_candidate, snapshot
from research.state import State


class DummyQueue:
    def __init__(self, run, settings):
        self.run, self.settings = run, settings
        self.protocol = {"frozen": True}
        self.assets_id = "synthetic-assets"
        self.state = State(run / "state.sqlite")
        self.calls = []
        self.fail_final = False

    def job(self, candidate, domain, seed, phase, **extra):
        job = {"commit": candidate["commit"], "design": candidate["design"],
               "domain": domain, "seed": seed, "phase": phase, **extra}
        return {**job, "id": fingerprint(job)}

    def folder(self, job):
        return self.run / "mock-jobs" / job["id"]

    def submit(self, job, **kwargs):
        previous = self.state.latest(job["id"])
        if previous:
            return previous
        if job["phase"] == "test" and self.fail_final and any(x["phase"] == "test" for x in self.calls):
            raise InterruptedError("synthetic interrupt during evaluation")
        if job["phase"] == "test":
            assert self.run.joinpath("final.lock.json").is_file()
            assert sha256(kwargs["checkpoint"]) == job["checkpoint_hash"]
        self.calls.append(job)
        cp = self.folder(job) / "worker/checkpoint.pt"
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(job["id"])
        mse = {"D-Gate": 1.0, "P-Attn": .6, "SpecTF-original": .8}.get(job["design"]["experiment"], 1.1)
        if job.get("treatment") in ("blank", "lagged"):
            mse += .4
        out = {"attempt": 1, "status": "complete", "job": job["id"], "job_spec": job,
               "metrics": {"mse": mse, "mae": mse}, "checkpoint": sha256(cp)}
        self.state.record(job["id"], "final" if job["phase"] == "test" else "search", out)
        return out


class ResearchTests(unittest.TestCase):
    def setUp(self):
        cleanup = tempfile.TemporaryDirectory()
        self.addCleanup(cleanup.cleanup)
        self.run = Path(cleanup.name)
        self.settings = load_json(ROOT / "configs/research.example.json")

    def release_repo(self):
        repo = self.run / "repository"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        path = repo / "text_ts/candidate.py"
        path.parent.mkdir()
        path.write_text("model = 1\n")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture", "-c", "user.email=fixture@local",
                        "commit", "-qm", "fixture"], check=True)
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    def test_agent_promotion_final_lock_and_resume(self):
        base = self.release_repo()
        self.settings["search"].update(seeds=[0, 1], extra_seeds=[], rounds=1)
        queue = DummyQueue(self.run, self.settings)
        seen = []

        def propose_fixture(settings, run, parent, number, evidence):
            seen.append(evidence)
            self.assertEqual(0, evidence["validation"]["wins"])
            return {"commit": base, "parent": parent["id"], "hypothesis": "Test raw gate",
                    "design": {"experiment": "P-Attn", "route": "R0", "readout": "A",
                               "stats": False, "lora": False}}

        queue.fail_final = True
        with self.assertRaises(InterruptedError):
            Controller(queue, base, propose_fixture).run_search()
        lock = load_json(self.run / "final.lock.json")
        self.assertEqual(lock["candidate"]["design"]["experiment"], "P-Attn")
        self.assertEqual(1, len(seen))
        queue.fail_final = False
        report = Controller(queue, base, propose_fixture).run_search()
        self.assertTrue(report["target_met"])
        self.assertEqual(len(DATA), report["comparison"]["wins"])
        self.assertEqual("complete", queue.state.get("phase"))
        self.assertEqual(len(queue.calls), len({item["id"] for item in queue.calls}))
        self.assertEqual(1, len(seen))
        self.assertEqual(lock, load_json(self.run / "final.lock.json"))
        self.assertTrue((self.run / "final/selected-source.tar.gz").is_file())

    def test_candidate_commit_and_edit_boundary(self):
        base = self.release_repo()
        proposal = export(self.run / "repository", base, self.run / "proposal")
        (proposal / "text_ts/candidate.py").write_text("model = 2\n")
        picked = record_candidate(self.run, base, proposal, 1)
        self.assertNotEqual(base, picked)
        (proposal / "extra.py").write_text("forbidden = True\n")
        with self.assertRaisesRegex(ValueError, "protected"):
            record_candidate(self.run, base, proposal, 2)

    def test_forecast_snapshot_has_only_causal_history(self):
        series = {"domain": "Economy", "lookback": 2, "horizon": 1, "center": 0, "scale": 1,
                  "csv_sha": "fixture", "protocol": "full", "stats_mean": [], "stats_sd": [],
                  "dates": ["d0", "d1", "d2", "d3"], "ids": ["d0", "d1", "d2", "d3"],
                  "raw": [0, 1, 2, 999], "scaled": [0, 1, 2, 999],
                  "reports": ["a", "b", "c", "future"], "splits": {"test": [3]}}
        case = history_case(series, 3, "lagged")
        self.assertEqual([1, 2], case["raw"])
        self.assertEqual(["a", "b"], case["reports"])
        self.assertEqual(["", ""], history_case(series, 3, "blank")["reports"])
        self.assertNotIn("999", json.dumps(case))
        self.assertEqual(1, score(series, "test", [[998]])["mse"])
        with self.assertRaises(ValueError):
            score(series, "test", [[float("nan")]])

    def test_streaming_worker_receives_one_history_before_each_response(self):
        script = (
            'import json,sys\n'
            'for line in sys.stdin:\n'
            ' print(json.dumps([json.loads(line)["history"][-1]]), flush=True)\n'
        )
        with subprocess.Popen([sys.executable, "-u", "-c", script], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as worker:
            try:
                for value in (1, 2):
                    self.assertEqual([value], ask(worker, {"history": [value]}, time.monotonic() + 5))
            finally:
                worker.stdin.close()

    def test_external_test_baselines_require_a_final_lock(self):
        with self.assertRaisesRegex(ValueError, "final lock"):
            external_scores(self.run, {"references": {}}, "test", [0])

    def test_queue_reuses_receipt_and_retries_interrupted_attempt(self):
        base = self.release_repo()
        protocol = {"domains": {"Economy": "synthetic"}}
        queue = Queue(self.run, self.settings, protocol, "synthetic")
        job = queue.job({"commit": base, "design": {"experiment": "E0"}}, "Economy", 0, "confirm")
        item = queue.folder(job)
        item.mkdir(parents=True)
        queue.state.record(job["id"], "search", {
            "job": job["id"], "attempt": 1, "started": 0, "timeout": 3, "status": "running"})
        launched = []

        def mock_spawn(args, **kwargs):
            spec = load_json(args[-2])
            launched.append(spec["attempt"])
            write(item / "result.json", {"job": job["id"], "attempt": spec["attempt"],
                  "status": "complete", "gpu_seconds": 5, "checkpoint": "mock", "metrics": {"mse": 1, "mae": 1}})
            return subprocess.CompletedProcess(args, 0)

        class Worker:
            def __init__(self, args, **kwargs):
                self.result = mock_spawn(args, **kwargs)
            def wait(self):
                return self.result.returncode

        snapshot(self.run, base)
        with patch("research.queue.subprocess.Popen", Worker):
            result = queue.submit(job)
            repeated = queue.submit(job)
        self.assertEqual([2], launched)
        self.assertEqual(result, repeated)
        self.assertEqual((2, 8), queue.state.spent("search"))


if __name__ == "__main__":
    unittest.main()
