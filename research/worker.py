"""Sandboxed training and sequential inference entry points."""
import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from text_ts.data import Series
from text_ts.qwen import Teacher, save_pt
from text_ts.run import Runner, experiment

DEVICE = "cuda:0"


def make_series(data):
    return Series(**{**data, "raw": np.asarray(data["raw"], dtype=np.float32),
        "scaled": np.asarray(data["scaled"], dtype=np.float32),
        "stats_mean": np.asarray(data["stats_mean"], dtype=np.float32),
        "stats_sd": np.asarray(data["stats_sd"], dtype=np.float32)})


def make_runner(series, job):
    cache = Path("/cache")
    spec = job["design"]
    if spec["experiment"] == "SpecTF-original":
        from .official import OfficialRunner
        return OfficialRunner(series, DEVICE, job["seed"], cache)
    design = experiment(spec["experiment"], spec.get("route", "R0"), spec.get("readout", "A"),
                        spec.get("stats", False), spec.get("lora", False))
    engine = (Teacher("/qwen", cache, DEVICE, asset_fingerprint=job["assets"])
              if design.needs_model else None)
    return Runner(series, design, engine, DEVICE, job["seed"])


def train(job):
    series = make_series(json.loads(Path("/input.json").read_text()))
    runner = make_runner(series, job)
    train_ids = np.asarray(series.splits["train"])
    val_ids = np.asarray(series.splits["val"])
    if job["phase"] == "smoke":
        train_ids = np.asarray(job["smoke_train"])
        val_ids = np.asarray(job["smoke_val"])
    budget = job["training"]
    output = Path("/output")
    cp = output / "checkpoint.pt"
    if cp.is_file():
        saved = torch.load(cp, weights_only=True, map_location="cpu")
        if saved["job"] != job["id"]:
            raise ValueError("Checkpoint belongs to another job")
        runner.restore(saved["state"])
    else:
        epoch, trace = runner.phase(train_ids, val_ids, budget["epochs"], budget["patience"],
                                    budget["batch"], budget["micro"])
        save_pt(cp, {"job": job["id"], "state": runner.state(), "epoch": epoch, "trace": trace})
    _, forecasts, _ = runner.score(val_ids, budget["micro"])
    stage = output / "predictions.tmp.json"
    stage.write_text(json.dumps(forecasts.tolist(), allow_nan=False))
    os.replace(stage, output / "predictions.json")


def infer(job):
    runner = None
    reply = sys.stdout
    for line in sys.stdin:
        # Library logs are sent to stderr, leaving stdout for forecasts only.
        with contextlib.redirect_stdout(sys.stderr), torch.no_grad():
            series = make_series(json.loads(line))
            if runner is None:
                runner = make_runner(series, job)
                saved = torch.load("/checkpoint.pt", weights_only=True, map_location="cpu")
                if saved["job"] != job["source_job"]:
                    raise ValueError("Unexpected inference checkpoint")
                runner.restore(saved["state"])
                runner.model.eval()
            else:
                runner.s = series
                runner.raw_cache.clear()
                runner.frozen_teacher_cache.clear()
            result = runner.forecast([series.lookback])[0].cpu().tolist()
        print(json.dumps(result, allow_nan=False), file=reply, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "infer"))
    a = p.parse_args()
    job = json.loads(Path("/job.json").read_text())
    {"train": train, "infer": infer}[a.mode](job)


if __name__ == "__main__":
    main()
