"""Minimal Linux mount namespace for candidate code and GPU workers."""
import contextlib
import csv
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def system_sandbox(*, network=False, python=False, gpu=None):
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
               "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/run"]
    if network:
        command.append("--share-net")
    mounts = ["/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/alternatives",
              "/etc/localtime", "/etc/passwd", "/etc/group", "/etc/ssl"]
    if network:
        mounts += ["/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/run/systemd/resolve"]
    if python:
        mounts += [sys.prefix, sys.base_prefix]
    if gpu:
        mounts += ["/sys"]
    covered = []
    for name in sorted(set(mounts), key=len):
        path = Path(name)
        if path.exists() and not any(parent in path.parents for parent in covered):
            command += ["--ro-bind", name, name]
            covered.append(path)
    if gpu:
        nodes = ["nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", f"nvidia{gpu['minor']}"]
        for name in nodes:
            path = f"/dev/{name}"
            if Path(path).exists():
                command += ["--dev-bind", path, path]
    return command


def process_env(*, gpu=None):
    path = "/usr/local/bin:/usr/bin:/bin"
    node = shutil.which("node")
    if node:
        path = f"{Path(node).parent}:{path}"
    env = {"PATH": path, "HOME": str(Path.home()), "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"}
    if gpu:
        env.update(CUDA_VISIBLE_DEVICES=gpu["uuid"], HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        extra = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                 if p.startswith(("/usr/", "/lib/", "/lib64/"))]
        if extra:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(extra)
    return env


def nvidia_rows(query):
    output = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15).stdout
    return [tuple(v.strip() for v in row) for row in csv.reader(output.splitlines()) if row]


def free_gpus(config):
    rows = nvidia_rows(["--query-gpu=index,uuid,minor_number,memory.free"])
    active = {row[0] for row in nvidia_rows(["--query-compute-apps=gpu_uuid,pid"]) if len(row) == 2}
    allowed = set(config["indices"])
    usable = []
    for index, uuid, minor, free in rows:
        if int(index) in allowed and uuid not in active and free.isdecimal() and int(free) >= config["min_free_mib"]:
            usable.append({"index": int(index), "uuid": uuid, "minor": int(minor), "free_mib": int(free)})
    return sorted(usable, key=lambda g: (-g["free_mib"], g["index"]))


@contextlib.contextmanager
def gpu_lease(config):
    root = Path(f"/tmp/text-ts-gpus-{os.getuid()}")
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise PermissionError(f"Unsafe GPU lease directory: {root}")
    deadline = time.monotonic() + config["wait_seconds"]
    while True:
        for gpu in free_gpus(config):
            with (root / gpu["uuid"]).open("a") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if any(other["uuid"] == gpu["uuid"] for other in free_gpus(config)):
                    yield gpu
                    return
        if time.monotonic() >= deadline:
            raise TimeoutError("No authorized idle GPU with sufficient free memory")
        time.sleep(min(10, max(0, deadline - time.monotonic())))
