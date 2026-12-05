"""Persistent, sequential job admission with retry and GPU budget accounting."""
import fcntl
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .common import ROOT, fingerprint, load_json, write
from .protocol import checked_data
from .repository import snapshot
from .state import State


class BudgetEnded(RuntimeError):
    pass


class JobFailed(RuntimeError):
    pass


@contextmanager
def lockfile(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield lock


class Queue:
    def __init__(self, run, settings, protocol, assets_id):
        self.run = run
        self.settings = settings
        self.assets_id = assets_id
        self.protocol = protocol
        self.state = State(run / "state.sqlite")
        self.budget = settings["budget"]

    def job(self, candidate, domain, seed, phase, **final):
        train = {key: self.settings["train"][key] for key in ("epochs", "patience", "batch", "micro")}
        if phase == "screen":
            train["epochs"] = self.settings["train"]["screen_epochs"]
        if phase == "smoke":
            train.update(epochs=1, patience=1, batch=1, micro=1)
        spec = {"design": candidate["design"], "commit": candidate["commit"], "domain": domain,
                "seed": seed, "phase": phase, "training": train, "assets": self.assets_id,
                "protocol": self.protocol["domains"][domain],
                **{key: value for key, value in final.items() if key in ("source_job", "treatment", "checkpoint_hash")}}
        if phase == "smoke":
            src = load_json(checked_data(self.run, self.protocol, domain, "val"))
            for split in ("train", "val"):
                origins = src["splits"][split]
                spec["smoke_" + split] = [next((i for i in origins if src["reports"][i - 1]), origins[0])]
        spec["id"] = fingerprint(spec)
        return spec

    def folder(self, job):
        lane = "final-jobs" if job["phase"] == "test" else "jobs"
        return self.run / lane / job["id"]

    def submit(self, job, *, checkpoint=None):
        lane = "final" if job["phase"] == "test" else "search"
        jid = job["id"]
        folder = self.folder(job)
        folder.mkdir(parents=True, exist_ok=True)
        cache = (self.run / "final-cache" / jid if lane == "final"
                 else self.run / "feature-cache" / job["commit"])
        cache.mkdir(parents=True, exist_ok=True)
        model_spec = folder / "job.json"
        write(model_spec, job)
        marker = folder / "result.json"
        while True:
            record = self.state.latest(jid)
            if marker.is_file():
                result = load_json(marker)
                if not record or result["attempt"] > record["attempt"] or result["job"] != jid:
                    raise ValueError(f"Unexpected worker receipt for {jid}")
                if result["attempt"] == record["attempt"]:
                    self.state.record(jid, lane, result)
                    record = result
            if record and record["status"] == "complete":
                return {**record, "job_spec": job}
            with lockfile(folder / "worker.lock") as lock:
                if lock is not None:
                    if record and record["status"] == "running":
                        # A worker may have committed its marker just before releasing the lock.
                        if marker.is_file() and load_json(marker)["attempt"] == record["attempt"]:
                            continue
                        elapsed = max(0, time.time() - record["started"])
                        record.update(status="failed", error="worker ended without a receipt",
                                      gpu_seconds=min(record["timeout"], elapsed))
                        self.state.record(jid, lane, record)
                    attempt = record["attempt"] + 1 if record else 1
                    if attempt > self.budget["max_attempts"]:
                        raise JobFailed(f"{job['domain']} {job['phase']} {jid[:10]}: {record.get('error')}")
                    spent_attempts, seconds = self.state.spent(lane)
                    left = self.budget[lane + "_gpu_hours"] * 3600 - seconds
                    if left <= 1 or spent_attempts >= self.budget[lane + "_attempts"]:
                        raise BudgetEnded(f"{lane} budget exhausted")
                    timeout = min(self.budget["job_timeout_seconds"], left)
                    spec = {"run": str(self.run), "folder": str(folder), "attempt": attempt, "timeout": timeout,
                            "protocol": self.protocol, "job": job, "model_spec": str(model_spec),
                            "source": str(snapshot(self.run, job["commit"])), "paths": self.settings["paths"],
                            "gpu": self.settings["gpu"], "cache": str(cache), "checkpoint": checkpoint,
                            "checkpoint_hash": job.get("checkpoint_hash")}
                    spec_path = folder / f"attempt-{attempt}.json"
                    write(spec_path, spec)
                    self.state.record(jid, lane, {"job": jid, "attempt": attempt, "status": "running",
                                                  "started": time.time(), "timeout": timeout})
                    with (folder / "controller.log").open("ab") as log:
                        worker = subprocess.Popen([sys.executable, "-m", "research.job", str(spec_path),
                                                   str(lock.fileno())], cwd=ROOT, pass_fds=(lock.fileno(),),
                                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                  start_new_session=True)
                    # The child holds the lease. It can finish and publish its receipt after a restart.
                    lock.close()
                    worker.wait()
                    continue
            time.sleep(2)
