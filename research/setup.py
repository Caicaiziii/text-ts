"""Install the pinned target-side dependencies and prepare public assets."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .agent import check_cli
from .common import ARIS_REVISION, CODEX_VERSION, DATA, MMTS_REVISION, ROOT, SPECTF_REVISION, load_config, sha256
from .repository import git

ARIS_URL = "https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep.git"
SPECTF_URL = "https://github.com/hiepnh137/SpecTF.git"
AQI_RAR = "6d9e4dc5c2d7143d66f52267b2a19cfcd60fcb4cc8cff8b4f43c01351ffd7f77"


def checkout(path, url, rev):
    if path.exists():
        if git(path, "rev-parse", "HEAD") != rev or git(path, "status", "--porcelain"):
            raise ValueError(f"Use a clean checkout of {rev}: {path}")
        return
    path.mkdir(parents=True)
    try:
        git(path, "init", "-q")
        git(path, "remote", "add", "origin", url)
        git(path, "fetch", "--depth", "1", "origin", rev)
        git(path, "checkout", "--detach", rev)
    except BaseException:
        shutil.rmtree(path)
        raise


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    for domain, (relative, expected) in DATA.items():
        dst = root / relative
        if dst.is_file():
            if sha256(dst) == expected:
                continue
            raise ValueError(f"Refusing to replace mismatched dataset: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if domain == "Environment":
            archive = dst.with_suffix(".rar.part")
            source = relative.replace(".csv", ".rar")
        else:
            archive = dst.with_suffix(".csv.part")
            source = relative
        url = f"https://raw.githubusercontent.com/AdityaLab/MM-TSFlib/{MMTS_REVISION}/data/{source}"
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output", str(archive), url], check=True)
        if domain == "Environment":
            if sha256(archive) != AQI_RAR:
                raise ValueError("AQI archive checksum mismatch")
            expanded = dst.with_suffix(".csv.part")
            with expanded.open("wb") as csv:
                subprocess.run(["bsdtar", "-xOf", str(archive), dst.name], stdout=csv, check=True)
            archive.unlink()
            archive = expanded
        if sha256(archive) != expected:
            raise ValueError(f"Download checksum mismatch: {domain}")
        archive.replace(dst)


def install(settings, use_existing):
    if sys.platform != "linux" or sys.version_info < (3, 10):
        raise ValueError("Run target setup on Linux in a Python 3.10+ research environment")
    p = {key: Path(value) for key, value in settings["paths"].items()}
    for tool in ("git", "bwrap", "tmux", "nvidia-smi"):
        if not shutil.which(tool):
            raise ValueError(f"Missing target command: {tool}")
    if not use_existing:
        for tool in ("npm", "curl", "bsdtar"):
            if not shutil.which(tool):
                raise ValueError(f"Missing setup command: {tool}")
        index = os.environ.get("TEXT_TS_PIP_INDEX", "https://pypi.tuna.tsinghua.edu.cn/simple")
        subprocess.run([sys.executable, "-m", "pip", "install", "--index-url", index, "-r",
                        str(ROOT / "requirements.txt")], check=True)
        p["codex"].mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "install", "--prefix", str(p["codex"]), "--no-audit", "--no-fund",
                        f"@openai/codex@{CODEX_VERSION}"], check=True)
        checkout(p["aris"], ARIS_URL, ARIS_REVISION)
        checkout(p["spectf"], SPECTF_URL, SPECTF_REVISION)
        download(p["data"])
        from huggingface_hub import snapshot_download
        snapshot_download("Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                          local_dir=p["qwen"], allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
        snapshot_download("openai-community/gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
                          local_dir=p["gpt2"], allow_patterns=["model.safetensors", "*.json", "merges.txt"])
    check_cli(settings)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--use-existing-assets", action="store_true")
    a = p.parse_args()
    install(load_config(a.config), a.use_existing_assets)


if __name__ == "__main__":
    main()
