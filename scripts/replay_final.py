"""Replay the original RBA external final judge in a fresh local task directory."""

import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RBA_COMMIT = "9d1301de6995f0b54d2783f566ac8e014db1ccc7"


def main():
    tracking = (ROOT / "candidate.patch").is_file()
    assets = Path(os.environ["ASSETS" if tracking else "RFSEG_ASSETS"]).resolve()
    manifest = ROOT / (
        "results/phase1/rba-launch.sha256" if tracking else "results/rba-launch.sha256"
    )
    expected_manifest = (
        "7914e2f8706f9085a156816fea37449bedfa82b30afd95010b4096693713742e"
        if tracking
        else "2fa1aef41626b6c018a075d857665af50a369d89a0578b0cc240201ffce89d7f"
    )
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected_manifest:
        raise ValueError(
            "The published launch list differs from the original RBA contract"
        )
    for line in manifest.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        with (ROOT / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Launch fingerprint differs for {relative}")
    parent = ROOT / "local_runs/replays"
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    case = work / "review"
    (case / "clawo").mkdir(parents=True)
    (case / "ws").symlink_to(ROOT, target_is_directory=True)
    shutil.copyfile(manifest, case / "clawo/judge.sha256")
    framework = work / "rba"
    subprocess.run(["git", "init", "-q", str(framework)], check=True)
    git = ["git", "-C", str(framework)]
    subprocess.run(
        [
            *git,
            "fetch",
            "-q",
            "--depth=1",
            "https://github.com/DAGroup-PKU/ResearchBoost-Agent.git",
            RBA_COMMIT,
        ],
        check=True,
    )
    subprocess.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    if (
        subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        != RBA_COMMIT
    ):
        raise ValueError("Unexpected RBA revision")
    python_bin = str(Path(sys.executable).parent)
    (case / "sandbox.env").write_text(
        f'export PATH={shlex.quote(python_bin)}:"$PATH"\n'
    )
    env = dict(
        os.environ,
        WORK=str(work),
        LOCAL=str(work / "scratch"),
        ASSETS=str(assets),
        SANDBOX_MODE="direct",
        CUDA_VISIBLE_DEVICES="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    entry = "bench/bench.py"
    goal = framework / "goal/clawo"
    subprocess.run(
        ["bash", str(goal / "judge.sh"), "review", "0", entry], check=True, env=env
    )
    original_minimum, review_minimum = ("2.5316", "3.0") if tracking else ("1.5", "2.5")
    for minimum in (original_minimum, review_minimum):
        subprocess.run(
            [sys.executable, str(goal / "accept.py"), "review", minimum],
            check=True,
            env=env,
        )
    print(
        "Official check and acceptance completed:",
        (ROOT / "runs/clawo-final/latest/check.json").resolve(),
    )


if __name__ == "__main__":
    main()
