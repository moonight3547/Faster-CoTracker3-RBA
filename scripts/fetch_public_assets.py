"""Fetch only the twenty upstream Kubric sequences in the frozen CoTracker3 case."""

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path

DATASET_REVISION = "a23b6e6e332595c9d92944680a10415e93bfd1e1"
FROZEN_DATA = "/root/gpufree-data/cotracker_assets/data/"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--assets",
        type=Path,
        default=Path(os.environ.get("ASSETS", "/root/gpufree-data/cotracker_assets")),
    )
    p.add_argument("--sequences", nargs="*", type=int, default=list(range(20)))
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "task/formulation.json").read_text())["inputs"]
    for number in args.sequences:
        if number not in range(20):
            raise ValueError("Expected frozen sequence 0..19")
        seq = f"{number:04d}"
        split = "kubric" if number < 16 else "kubric_val/kubric"
        prefix = f"{split}/kubric_movi_f_120_frames_dense/movi_f/"
        expected = {
            k.removeprefix(FROZEN_DATA + prefix): v["value"]
            for k, v in manifest.items()
            if k.startswith(FROZEN_DATA + prefix + seq + "/")
        }
        assert len(expected) == 121
        target = args.assets / "data" / prefix
        if all(
            (target / k).is_file() and sha(target / k) == h for k, h in expected.items()
        ):
            print("Verified", seq, flush=True)
            continue
        url = f"https://huggingface.co/datasets/facebook/CoTracker3_Kubric/resolve/{DATASET_REVISION}/{seq}.tar.gz"
        seen = set()
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target, prefix="partial-") as scratch:
            tmp = Path(scratch)
            req = urllib.request.Request(
                url, headers={"User-Agent": "Faster-CoTracker3-case/1"}
            )
            with (
                urllib.request.urlopen(req, timeout=180) as resp,
                tarfile.open(fileobj=resp, mode="r|gz") as archive,
            ):
                for member in archive:
                    name = member.name.removeprefix("./")
                    if name not in expected:
                        continue
                    if not member.isfile() or name in seen:
                        raise ValueError(name)
                    dest = tmp / name
                    if not dest.resolve().is_relative_to(tmp.resolve()):
                        raise ValueError(name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = archive.extractfile(member)
                    h = hashlib.sha256()
                    with dest.open("wb") as f:
                        while chunk := src.read(1 << 20):
                            f.write(chunk)
                            h.update(chunk)
                    if h.hexdigest() != expected[name]:
                        raise ValueError(f"Data digest mismatch: {name}")
                    seen.add(name)
            if seen != set(expected):
                raise ValueError("Archive incomplete: " + seq)
            for name in sorted(expected):
                dest = target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp / name, dest)
        print("Fetched and verified", seq, "121 files", flush=True)


if __name__ == "__main__":
    main()
