"""Run a single leased experiment and publish a scored completion marker."""
import argparse
import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

from .common import load_json, sha256, write
from .protocol import checked_data, history_case, score
from .sandbox import gpu_lease, process_env, system_sandbox


def sandbox_command(spec, gpu, worker_output, input_path=None, checkpoint=None):
    cmd = system_sandbox(python=True, gpu=gpu)
    binds = [(spec["source"], "/project"), (spec["model_spec"], "/job.json")]
    design = spec["job"]["design"]
    if design["experiment"] == "SpecTF-original":
        binds += [(spec["paths"]["spectf"], "/spectf"), (spec["paths"]["gpt2"], "/gpt2")]
    elif design["experiment"] not in ("E0", "iTransformer"):
        binds.append((spec["paths"]["qwen"], "/qwen"))
    if input_path:
        binds.append((input_path, "/input.json"))
    if checkpoint:
        binds.append((checkpoint, "/checkpoint.pt"))
    for source, target in binds:
        cmd += ["--ro-bind", str(source), target]
    if worker_output:
        cmd += ["--bind", str(worker_output), "/output"]
    cmd += ["--bind", spec["cache"], "/cache", "--chdir", "/project"]
    return [*cmd, "--", sys.executable, "-u", "-m", "research.worker",
            "infer" if checkpoint else "train"]


def ask(worker, case, deadline):
    payload = memoryview((json.dumps(case, allow_nan=False) + "\n").encode())
    data = bytearray()
    for pipe in (worker.stdin, worker.stdout):
        os.set_blocking(pipe.fileno(), False)
    with selectors.DefaultSelector() as ready:
        ready.register(worker.stdin, selectors.EVENT_WRITE)
        ready.register(worker.stdout, selectors.EVENT_READ)
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Inference time limit exceeded")
            for key, _ in ready.select(left):
                if key.fileobj is worker.stdin:
                    payload = payload[os.write(key.fd, payload):]
                    if not payload:
                        ready.unregister(key.fd)
                else:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        raise RuntimeError("Inference worker exited before returning a forecast")
                    data.extend(chunk)
                    if len(data) > 1 << 20:
                        raise ValueError("Forecast response exceeds limit")
                    if b"\n" in data:
                        if payload or not data.endswith(b"\n") or data.count(b"\n") != 1:
                            raise ValueError("Expected one forecast per history request")
                        return json.loads(data)


def infer(spec, gpu, series, checkpoint, log, timeout):
    job = spec["job"]
    cmd = sandbox_command(spec, gpu, None, checkpoint=checkpoint)
    deadline = time.monotonic() + timeout
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                          env=process_env(gpu=gpu), bufsize=0) as worker:
        try:
            forecasts = [ask(worker, history_case(series, origin, job["treatment"]), deadline)
                         for origin in series["splits"]["test"]]
            worker.stdin.close()
            if worker.wait(timeout=max(.1, deadline - time.monotonic())) != 0:
                raise RuntimeError("Inference worker exited with failure")
            return forecasts
        finally:
            if worker.poll() is None:
                worker.kill()


def execute(spec, gpu, log, timeout):
    job = spec["job"]
    folder = Path(spec["folder"])
    run = Path(spec["run"])
    split = "test" if job["phase"] == "test" else "val"
    path = checked_data(run, spec["protocol"], job["domain"], split)
    series = load_json(path)
    if split == "test":
        checkpoint = Path(spec["checkpoint"])
        if sha256(checkpoint) != spec["checkpoint_hash"]:
            raise ValueError("Locked checkpoint checksum changed")
        future = infer(spec, gpu, series, checkpoint, log, timeout)
        write(folder / "predictions.json", future)
        return score(series, "test", future), None
    output = folder / "worker"
    output.mkdir(exist_ok=True)
    cmd = sandbox_command(spec, gpu, output, input_path=path)
    subprocess.run(cmd, env=process_env(gpu=gpu), stdout=log, stderr=subprocess.STDOUT,
                   timeout=timeout, check=True)
    cp = output / "checkpoint.pt"
    if not cp.is_file() or cp.is_symlink():
        raise ValueError("Worker did not publish a regular checkpoint")
    valid = job.get("smoke_val")
    forecasts = output / "predictions.json"
    if forecasts.is_symlink() or not forecasts.is_file():
        raise ValueError("Worker did not publish regular forecasts")
    metrics = score(series, "val", load_json(forecasts), valid)
    return metrics, sha256(cp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("lock_fd", type=int)
    a = p.parse_args()
    # The launcher already owns the flock. Keep it until the completion marker exists.
    os.fstat(a.lock_fd)
    spec = load_json(a.spec)
    folder = Path(spec["folder"])
    started = None
    gpu = None
    result = {"job": spec["job"]["id"], "attempt": spec["attempt"]}
    with (folder / f"attempt-{spec['attempt']}.log").open("ab", buffering=0) as log:
        try:
            with gpu_lease(spec["gpu"]) as gpu:
                started = time.monotonic()
                metrics, checkpoint = execute(spec, gpu, log, spec["timeout"])
                result.update(status="complete", metrics=metrics, checkpoint=checkpoint)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            result.update(status="failed", error=str(exc))
        result["gpu"] = gpu
        result["gpu_seconds"] = 0.0 if started is None else time.monotonic() - started
        write(folder / "result.json", result)


if __name__ == "__main__":
    main()
