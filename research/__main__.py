"""Target entry points for the autonomous MM-TSFlib research project."""
import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .agent import check_cli, credentials, probe
from .common import ARIS_REVISION, DATA, SPECTF_REVISION, fingerprint, load_config, load_json, run_id, sha256, write
from .controller import Controller
from .finalize import finalize
from .protocol import prepare
from .queue import Queue, lockfile
from .repository import git, init_repository
from .sandbox import free_gpus, gpu_lease, process_env, system_sandbox
from .state import State


PACKAGES = ("torch", "transformers", "pandas", "numpy", "Pillow", "accelerate", "safetensors",
            "tokenizers", "huggingface-hub", "einops", "reformer-pytorch")


def inspect_assets(settings, check_gpu=True):
    if sys.platform != "linux" or sys.version_info < (3, 10):
        raise ValueError("The research host must run Linux with Python >= 3.10")
    for tool in ("bwrap", "git", "node", "tmux", "nvidia-smi"):
        if not shutil.which(tool):
            raise ValueError(f"Missing host command: {tool}")
    packages = {name: importlib.metadata.version(name) for name in PACKAGES}
    paths = {key: Path(value) for key, value in settings["paths"].items()}
    roots = tuple(map(Path, ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/sys",
                            sys.prefix, sys.base_prefix)))
    node_dir = Path(shutil.which("node")).parent
    for private in (paths["data"], paths["runs"]):
        public_mounts = (*roots, node_dir, paths["aris"], paths["spectf"], paths["qwen"], paths["gpt2"], paths["codex"])
        if any(mount == private or mount in private.parents for mount in public_mounts):
            raise ValueError(f"Private data and runs must stay outside worker/agent mounts: {private}")
    for key, revision in (("aris", ARIS_REVISION), ("spectf", SPECTF_REVISION)):
        if git(paths[key], "rev-parse", "HEAD") != revision or git(paths[key], "status", "--porcelain"):
            raise ValueError(f"{key} checkout must be clean and pinned to {revision}")
    check_cli(settings)
    for domain, (relative, expected) in DATA.items():
        if sha256(paths["data"] / relative) != expected:
            raise ValueError(f"Invalid dataset checksum: {domain}")
    qwen = load_json(paths["qwen"] / "config.json")
    if qwen.get("model_type") != "qwen3_5" or qwen["text_config"]["hidden_size"] != 4096:
        raise ValueError("Formal runs require Qwen3.5-9B")
    shards = set(load_json(paths["qwen"] / "model.safetensors.index.json")["weight_map"].values())
    if len(shards) != 4 or sum((paths["qwen"] / name).stat().st_size for name in shards) != 19306310880:
        raise ValueError("Incomplete Qwen3.5-9B snapshot")
    result = {}
    for name in ("qwen", "gpt2"):
        path = paths[name]
        files = sorted(f for f in path.iterdir() if f.is_file() and f.suffix in
                       (".json", ".jinja", ".safetensors", ".txt") and f.name != "verified_manifest.json")
        if any(f.is_symlink() for f in files):
            raise ValueError(f"Store {name} model files directly, not as links to another mount")
        if not {"config.json"} <= {f.name for f in files} or not any(f.suffix == ".safetensors" for f in files):
            raise ValueError(f"Incomplete {name} model snapshot")
        result[name] = {f.name: sha256(f) for f in files}
    if check_gpu:
        with gpu_lease({**settings["gpu"], "wait_seconds": 0}) as gpu:
            cmd = system_sandbox(python=True, gpu=gpu)
            subprocess.run([*cmd, "--", sys.executable, "-c",
                            "import torch; assert torch.cuda.is_available(); "
                            "assert torch.empty(1, device='cuda').is_cuda"],
                           env=process_env(gpu=gpu), check=True, timeout=50)
    return {"models": result, "aris": ARIS_REVISION, "spectf": SPECTF_REVISION,
            "python": list(sys.version_info[:3]),
            "packages": packages}


def paths_for(config_path, label):
    settings = load_config(config_path)
    return settings, Path(settings["paths"]["runs"]) / run_id(label)


def initialize(settings, run, *, check_relay=True):
    settings_path = run / "settings.json"
    if settings_path.exists() and load_json(settings_path) != settings:
        raise ValueError("Run configuration is frozen. Use another run ID for changes")
    if not settings_path.exists():
        write(settings_path, settings)
    state = State(run / "state.sqlite")
    old = state.get("environment")
    current = inspect_assets(settings, check_gpu=old is None)
    if old and current != old:
        raise ValueError("Models, tool revisions or Python dependencies have changed")
    state.set("environment", current)
    base = init_repository(run)
    protocol = prepare(settings, run)
    protocol_hash = fingerprint(protocol)
    if state.get("protocol", protocol_hash) != protocol_hash:
        raise ValueError("Frozen benchmark manifest changed")
    state.set("protocol", protocol_hash)
    queue = Queue(run, settings, protocol, fingerprint(current))
    if check_relay and not (run / "final.lock.json").exists():
        _, relay, model = credentials(settings)
        identity = fingerprint([relay, model, settings["agent"]["effort"]])
        previous = state.get("relay")
        if previous and previous != identity:
            raise ValueError("Run was started with a different API provider or model")
        if not previous:
            probe(settings, run / "agent")
            state.set("relay", identity)
    return Controller(queue, base)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest="command", required=True)
    preflight = cli.add_parser("preflight")
    preflight.add_argument("config")
    preflight.add_argument("--relay", action="store_true")
    for command in ("start", "smoke"):
        sub = cli.add_parser(command)
        sub.add_argument("config")
        sub.add_argument("id")
    for command in ("resume", "finalize", "status"):
        cli.add_parser(command).add_argument("run", type=Path)
    a = p.parse_args()
    if a.command == "preflight":
        import tempfile
        settings = load_config(a.config)
        inspect_assets(settings)
        print("Asset fingerprints, environment and sandbox GPU probe passed.")
        if a.relay:
            with tempfile.TemporaryDirectory(prefix="text-ts-relay-") as tmp:
                probe(settings, Path(tmp))
            print("Codex relay tool-call round trip passed.")
        return
    if a.command in ("start", "smoke"):
        settings, run = paths_for(a.config, a.id)
        run.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        run = a.run.resolve()
        settings = load_config(run / "settings.json")
        expected = Path(settings["paths"]["runs"]) / run_id(run.name)
        if run != expected:
            raise ValueError(f"Run directory must match the frozen run root: {expected}")
    if a.command == "status":
        state = State(run / "state.sqlite")
        progress = state.get("progress", {})
        print({"run": str(run), "phase": state.get("phase", "setup"), "round": progress.get("round", 0),
               "search": state.spent("search"), "final": state.spent("final"),
               "agent_calls": state.get("agent_calls", 0)})
        return
    if not os.environ.get("TMUX"):
        raise ValueError("Use the project shell entry point or run this command in tmux")
    with lockfile(run / "controller.lock") as lock:
        if lock is None:
            raise ValueError("This research already has an active controller")
        if a.command == "finalize" and not (run / "final.lock.json").exists():
            raise ValueError("A validation-selected final lock is required")
        control = initialize(settings, run, check_relay=a.command in ("start", "resume"))
        if a.command == "smoke":
            results = control.smoke()
            print("Smoke passed", [r["job_spec"]["id"] for r in results])
        elif a.command == "finalize":
            finalize(control.queue, load_json(run / "final.lock.json"))
            print(run / "final/REPORT.md")
        else:
            control.run_search()
            print(run / "final/REPORT.md")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"research: {exc}", file=sys.stderr)
        sys.exit(1)
