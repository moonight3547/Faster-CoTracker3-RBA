"""Repeat the R38 visibility/confidence loss-omission control with the frozen judge."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    choice = json.loads((ROOT / "FINAL.json").read_bytes())
    parent = ROOT / "local_runs"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        tree = Path(tmp) / "tree"
        shutil.copytree(
            ROOT / choice["tree"],
            tree,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
        )
        loss = tree / "cotracker/models/core/cotracker/losses.py"
        body = loss.read_text()
        for fragment in (
            "return total_bce_loss / len(vis_preds)",
            "return total_logprob_loss / len(tracks)",
        ):
            assert body.count(fragment) == 1
            body = body.replace(fragment, fragment.replace("return ", "return 0.0 * "))
        loss.write_text(body)
        out = Path(tempfile.mkdtemp(prefix="semantic-result-", dir=parent))
        subprocess.run(
            [
                sys.executable,
                "bench/bench.py",
                "check",
                "--tree",
                str(tree),
                "--config",
                choice["config"],
                "--out",
                str(out),
                "--skip-timing",
            ],
            cwd=ROOT,
        )
        result = json.loads((out / "check.json").read_bytes())
        print(result["status"], out)
        if result["status"] != "INCORRECT":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
