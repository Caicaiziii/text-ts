"""Pin source snapshots and record the single editable candidate file in Git."""
import io
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .common import EDITABLE, ROOT, sha256


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args],
                          stdout=subprocess.PIPE, check=True).stdout.decode().strip()


def init_repository(run):
    path = run / "repository"
    if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Commit project changes before starting a reproducible run")
    if path.exists():
        base = git(path, "rev-parse", "refs/heads/research-base")
        if git(ROOT, "rev-parse", "HEAD") != base:
            raise ValueError(f"Resume with the original controller revision: {base}")
        return base
    tmp = Path(tempfile.mkdtemp(prefix="repo-", dir=run))
    try:
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--no-checkout", str(ROOT), str(tmp)], check=True)
        base = git(tmp, "rev-parse", "HEAD")
        git(tmp, "update-ref", "refs/heads/research-base", base)
        tmp.rename(path)
        return base
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def export(repo, commit, target):
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        source = Path(tmp).resolve() / "source"
        source.mkdir()
        archive = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=tar", commit])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for member in tar.getmembers():
                resolved = (source / member.name).resolve()
                if source not in resolved.parents or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unexpected tracked file: {member.name}")
            tar.extractall(source)
        source.rename(target)
    return target


def snapshot(run, commit):
    return export(run / "repository", commit, run / "sources" / commit)


def tracked_files(path):
    return {p.relative_to(path).as_posix(): sha256(p)
            for p in path.rglob("*") if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts}


def record_candidate(run, parent, proposal, round_number):
    base = snapshot(run, parent)
    approved = proposal / EDITABLE
    if not approved.is_file() or approved.is_symlink() or approved.stat().st_size > 128 * 1024:
        raise ValueError("Expected a regular and bounded candidate.py")
    before, after = tracked_files(base), tracked_files(proposal)
    if {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)} - {EDITABLE}:
        raise ValueError("Candidate changed protected project files")
    content = approved.read_bytes()
    compile(content, EDITABLE, "exec")
    if content == (base / EDITABLE).read_bytes():
        return parent
    repo = run / "repository"
    with tempfile.TemporaryDirectory(dir=run) as folder:
        worktree = Path(folder) / "worktree"
        git(repo, "worktree", "add", "--detach", str(worktree), parent)
        try:
            (worktree / EDITABLE).write_bytes(content)
            git(worktree, "add", "--", EDITABLE)
            git(worktree, "-c", "user.name=Research Controller", "-c", "user.email=research@localhost",
                "commit", "-qm", f"Research candidate {round_number}")
            commit = git(worktree, "rev-parse", "HEAD")
            git(repo, "update-ref", f"refs/heads/candidate-{round_number}-{commit[:8]}", commit)
        finally:
            git(repo, "worktree", "remove", "--force", str(worktree))
    return commit
