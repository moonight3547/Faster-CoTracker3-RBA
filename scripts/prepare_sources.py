"""Rebuild the exact upstream, R38 and numerical evaluator source on a clean clone."""

import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
RBA = "9d1301de6995f0b54d2783f566ac8e014db1ccc7"


def git(*args, cwd=None):
    return subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", *map(str, args)], cwd=cwd, text=True
    ).strip()


def build_directory(dest, builder):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        prepared = Path(temporary) / "tree"
        builder(prepared)
        try:
            prepared.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise


def checkout(url, revision, dest):
    def fetch(prepared):
        git("init", "-q", prepared)
        git("remote", "add", "origin", url, cwd=prepared)
        git("fetch", "-q", "--depth=1", "origin", revision, cwd=prepared)
        git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=prepared)

    build_directory(dest, fetch)
    if git("rev-parse", "HEAD", cwd=dest) != revision:
        raise ValueError(f"Unexpected revision in {dest}")


def linux_digest(tree, skip):
    result = hashlib.sha256()
    files = sorted(
        tree.rglob("*"),
        key=lambda p: PurePosixPath(p.relative_to(tree).as_posix()).parts,
    )
    for file in files:
        rel = file.relative_to(tree)
        if (
            any(part in skip for part in rel.parts)
            or file.is_symlink()
            or not file.is_file()
        ):
            continue
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        result.update(rel.as_posix().encode() + b"\0" + digest.encode() + b"\n")
    return result.hexdigest()


def main():
    reference = ROOT / "targets/reference"
    candidate = ROOT / "targets/candidate-r38"
    checkout("https://github.com/facebookresearch/co-tracker.git", UPSTREAM, reference)
    if git("status", "--porcelain", "--untracked-files=no", cwd=reference):
        raise ValueError("Modified upstream reference")

    def build_candidate(dest):
        git("clone", "-q", "--no-hardlinks", reference, dest)
        git("apply", "--binary", ROOT / "candidate.patch", cwd=dest)

    build_directory(candidate, build_candidate)

    with tempfile.TemporaryDirectory() as scratch:
        rba = Path(scratch) / "rba"
        checkout("https://github.com/DAGroup-PKU/ResearchBoost-Agent.git", RBA, rba)
        numerics = ROOT / "numerics"
        numerics.mkdir(exist_ok=True)
        for file in (rba / "numerics").glob("*.py"):
            dest = numerics / file.name
            if dest.exists() and dest.read_bytes() != file.read_bytes():
                raise ValueError(f"Unexpected numerical evaluator file {dest}")
            shutil.copyfile(file, dest)

    sys.path.insert(0, str(ROOT))
    from bench.bench import TREE_SKIP, evaluator_sha256

    assert (
        linux_digest(reference, TREE_SKIP)
        == "c26d41caa12ea0a4d6194427a225875c43a66564e9bb2f530571ca8abae4dc34"
    )
    assert (
        linux_digest(candidate, TREE_SKIP)
        == "519269928575fbcaa76ce8b0b73c49de39553253a5dbdc4a0a8005b0ad732a05"
    )
    assert (
        evaluator_sha256()
        == "22b5b250dff76f34d0ae09e36181e60176bdf6690aed1188c1d7868fcf87445a"
    )
    print("Verified original reference, R38 candidate and frozen evaluator")


if __name__ == "__main__":
    main()
