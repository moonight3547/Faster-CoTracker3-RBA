"""CoTracker3 Offline training optimization bench (ResearchBoost-Agent frozen judge).

Commands:
  python bench/bench.py check         --tree <dir> --out <dir> [--config <file>] [--quick] [--skip-timing] [--n1]
  python bench/bench.py time          --tree <dir> --out <dir> [--config <file>]
  python bench/bench.py profile       --tree <dir> --out <dir> [--config <file>] [--nsys] [--iters N]
  python bench/bench.py baseline      --out <dir>
  python bench/bench.py e2e           --tree <dir> --out <dir> [--config <file>] [--steps N]
  python bench/bench.py record        --tree <dir> --out <dir> [--cases <file>] [--variant <v>] [--traj-seeds 42,43,...]
  python bench/bench.py loader        --tree <dir>
  python bench/bench.py init-weights  --tree <dir>
  python bench/bench.py freeze-inputs <path> ...
  python bench/bench.py hash          (prints current evaluator_sha256)

Verdict gates:
  0. Structure: AST comparison of train_on_kubric.py (`fetch_optimizer`, loss aggregation/weights
     in `forward_batch`, and `__main__`), plus bitwise-identical preloaded Kubric batches on the
     frozen Kubric train/val slice (`task/loader_digest.json`).
  1. Benefit: fresh torchrun processes with cold compile caches, preloaded Kubric sequences in pinned
     memory before warmup (`warmup=10`, `2 x 15` timed iterations).
     - Agent `check`: candidate timed once against frozen timing (`task/timing_ref.json`).
     - Harness `check --final` (requires `task/final-evaluation`): `ref_a -> cand -> ref_b`
       with interference checks and speedup > max(1.02, 1 + 2 * ref_spread).
  2. Numerics: 2-step deterministic case (`train_2step`) via unmodified `numerics/` (exact checks:
     `batch_digest`, `queries_valid`, `dead_gradient`, `missing_tensors`, finiteness, `step`, `lr`;
     baseline tolerances calibrated across reference repeats).
  3. Statistical: only when not bitwise identical. One paired 24-step deterministic trajectory on the
     first frozen seed (`numerics traj-compare --sigma-k 3`) against 6 frozen baseline seeds.
  4. End-to-End (`e2e`): short real training on candidate tree, checkpoint save, `strict=True` reload
     into fresh unmodified `targets/reference` model, and evaluation on held-out Kubric val slice.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows offline syntax/unit-test compatibility
    fcntl = None

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent


def _expand(value, allow_unresolved=False):
    if isinstance(value, str) and "$" in value:
        out = os.path.expandvars(value)
        if "$" in out and not allow_unresolved:
            raise SystemExit(f"{value}: set ASSETS (and any other variable it names) before running the bench")
        return out
    if isinstance(value, dict):
        return {k: _expand(v, allow_unresolved=allow_unresolved) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, allow_unresolved=allow_unresolved) for v in value]
    return value


def _load_cfg(allow_unresolved=False):
    return _expand(json.loads((BENCH / "bench.json").read_text(encoding="utf-8")), allow_unresolved=allow_unresolved)


RAW_CFG = _load_cfg(allow_unresolved=True)
sys.path.insert(0, str(BENCH))
import recipe  # noqa: E402

TIERS = ["N0", "N1", "N2", "N3", "N4", "N5"]
COST = {"gpu_seconds": 0.0, "gpu_runs": 0}
TREE_SKIP = {".git", "__pycache__", "wandb", "outputs", "figures", "logs", "checkpoints", "data"}
FROZEN_TRAIN_NODES = ("fetch_optimizer", "forward_batch_losses", "__main__")


def cfg():
    return _load_cfg(allow_unresolved=False)


def path(key):
    p = Path(_expand(key))
    return p if p.is_absolute() else (ROOT / p).resolve()


def log(msg):
    print(f"[bench {datetime.now():%H:%M:%S}] {msg}", flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_digest(d, suffixes=None):
    h = hashlib.sha256()
    d = Path(d)
    if not d.exists():
        return None
    for p in sorted(d.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if suffixes is not None and p.suffix not in suffixes:
            continue
        rel = p.relative_to(ROOT).as_posix() if ROOT in p.parents or p == ROOT else p.relative_to(d).as_posix()
        h.update(rel.encode() + b"\0" + sha256_file(p).encode() + b"\n")
    return h.hexdigest()


def evaluator_sha256():
    """Joint SHA-256 of the frozen judge: numerics/, bench/ code & config & frozen manifests."""
    files = sorted(p for p in (ROOT / "numerics").rglob("*.py"))
    files += sorted(
        p
        for p in BENCH.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix in (".py", ".json", ".yaml")
        and "ref" not in p.parts
    )
    if (BENCH / "records").exists():
        files += sorted(p for p in (BENCH / "records").rglob("*.json"))
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        h.update(rel.encode() + b"\0" + sha256_file(p).encode() + b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------- GPU runs

class GpuLock:
    def __init__(self, what, timeout=8 * 3600):
        self.what, self.timeout = what, timeout
        self.lock_path = Path(cfg()["gpu_lock"])

    def __enter__(self):
        if fcntl is None:
            self.t0 = time.time()
            return self
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.lock_path, "a+")
        t0, said = time.time(), False
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not said:
                    log(f"waiting for {self.lock_path} ({self.what}); do not wrap bench.py in flock")
                    said = True
                if time.time() - t0 > self.timeout:
                    raise SystemExit(f"could not get {self.lock_path} within {self.timeout}s for {self.what}")
                time.sleep(5)
        self.t0 = time.time()
        log(f"GPU lock held: {self.what}")
        return self

    def __exit__(self, *_):
        COST["gpu_seconds"] += (time.time() - self.t0) * cfg()["world_size"]
        COST["gpu_runs"] += 1
        if fcntl is not None:
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()


def cost():
    ws = RAW_CFG["world_size"]
    return {
        "gpu_hours": round(COST["gpu_seconds"] / 3600, 4),
        "gpu_runs": COST["gpu_runs"],
        "method": f"GPU lock hold time x {ws} GPU(s) (startup, warmup and failed runs included)",
    }


def scratch_dir(prefix):
    c = cfg()
    scratch = Path(c.get("scratch", "/tmp"))
    scratch.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(scratch).free / 2**30
    min_free = c.get("min_scratch_free_gib", 10)
    if free < min_free:
        raise SystemExit(f"{scratch} has only {free:.1f} GiB free (< {min_free}); clean up before measuring")
    return tempfile.TemporaryDirectory(prefix=prefix, dir=scratch)


def gpu_state():
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = []
    for line in q.stdout.strip().splitlines():
        idx, uid, mem, util = [x.strip() for x in line.split(",")]
        out.append({"index": int(idx), "uuid": uid, "memory_mib": int(mem), "util": int(util)})
    return out


def wait_idle(what, patience=300):
    t0 = time.time()
    while True:
        state = gpu_state()
        busy = [g for g in state if g["memory_mib"] > 1024 or g["util"] > 5]
        if not busy:
            return state, None
        if time.time() - t0 > patience:
            return state, f"GPUs busy for {patience}s before {what}: {busy}"
        time.sleep(10)


def _tagged(tag):
    if not hasattr(os, "getuid") or not Path("/proc").exists():
        return []
    me, pids = os.getuid(), []
    mark = f"COTRACKER_BENCH_RUN={tag}".encode()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if d.stat().st_uid == me and mark in (d / "environ").read_bytes().split(b"\0"):
                pids.append(int(d.name))
        except OSError:
            continue
    return pids


def _kill_tagged(tag):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = _tagged(tag)
        if not pids:
            return 0
        for p in pids:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        time.sleep(2)
    return len(_tagged(tag))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def base_env(tmp, cand_env=None, pythonpath=None):
    c = cfg()
    reserved = set(c["reserved_env"])
    py = Path(c["python"])
    env = {k: v for k, v in os.environ.items() if k not in reserved and not k.startswith("COTRACKER_BENCH")}
    env.update(cand_env or {})
    caches = Path(tmp) / "caches"
    env.update(
        {
            "TMPDIR": str(tmp),
            "TMP": str(tmp),
            "TEMP": str(tmp),
            "TORCHINDUCTOR_CACHE_DIR": str(caches / "inductor"),
            "TRITON_CACHE_DIR": str(caches / "triton"),
            "CUDA_CACHE_PATH": str(caches / "cuda"),
            "XDG_CACHE_HOME": str(caches / "xdg"),
            "MPLCONFIGDIR": str(caches / "mpl"),
            "HF_HOME": c["hf_home"],
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "PYTHONNOUSERSITE": "1",
            "PATH": f'{py.parent}:{os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")}',
            **({"LD_LIBRARY_PATH": os.environ["LD_LIBRARY_PATH"]} if "LD_LIBRARY_PATH" in os.environ else {}),
        }
    )
    env.pop("PYTHONPATH", None)
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in pythonpath)
    for v in ("inductor", "triton", "cuda", "xdg", "mpl"):
        (caches / v).mkdir(parents=True, exist_ok=True)
    return env


def run_gpu(cmd, cwd, env, log_file, what, timeout):
    c = cfg()
    tag = uuid.uuid4().hex[:12]
    with GpuLock(what):
        before, problem = wait_idle(what)
        if problem:
            return {"status": "INVALID", "reason": problem, "returncode": None, "gpus_before": before}
        env = dict(env, COTRACKER_BENCH_RUN=tag)
        if c.get("cpu_affinity"):
            cmd = ["taskset", "-c", c["cpu_affinity"], *cmd]
        t0 = time.time()
        status = None
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc, status = None, "TIMEOUT"
        wall = time.time() - t0
        if hasattr(os, "killpg"):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        left = _kill_tagged(tag)
        after, _ = wait_idle(f"{what} (after)", patience=60)
    res = {
        "status": status or "ok",
        "returncode": rc,
        "wall_s": round(wall, 1),
        "gpus_before": before,
        "gpus_after": after,
    }
    if status == "TIMEOUT":
        res["reason"] = f"{what} exceeded {timeout}s; process group killed; see {Path(log_file).name}"
    if left:
        res["warning"] = f"{left} processes of the run survived SIGKILL"
    if any(g["memory_mib"] > 1024 for g in after or []):
        res["warning"] = (res.get("warning", "") + " GPU memory still in use 60s after the run").strip()
    return res


def signatures(log_file):
    sigs = [(re.compile(x["regex"]), x["reason"]) for x in RAW_CFG.get("invalid_run_signatures", [])]
    hits, text = [], Path(log_file).read_text(errors="replace") if Path(log_file).exists() else ""
    for pattern, reason in sigs:
        m = pattern.search(text)
        if m:
            line = text[text.rfind("\n", 0, m.start()) + 1 : text.find("\n", m.end())]
            hits.append({"reason": reason, "line": line.strip()[:300]})
    return hits


def launch(argv, port=None):
    c = cfg()
    py = Path(c["python"])
    torchrun = Path(c["torchrun"]) if c.get("torchrun") else Path(shutil.which("torchrun") or str(py.parent / "torchrun"))
    return [
        str(torchrun),
        "--nnodes=1",
        f'--nproc-per-node={c["world_size"]}',
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(port or free_port()),
        *argv,
    ]


# ---------------------------------------------------------------- inputs & sources

def tree_digest(tree):
    h = hashlib.sha256()
    tree = Path(tree)
    for f in sorted(tree.rglob("*")):
        rel = f.relative_to(tree)
        if any(part in TREE_SKIP for part in rel.parts) or f.is_symlink() or not f.is_file():
            continue
        h.update(rel.as_posix().encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def file_fingerprint(p, kind):
    if kind == "sha256":
        return sha256_file(p)
    st = Path(p).stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def verify_inputs(when):
    form_path = ROOT / "task" / "formulation.json"
    if not form_path.exists():
        return {"when": when, "ok": True, "mismatches": {}, "checked": 0, "seconds": 0.0}
    form_data = json.loads(form_path.read_text(encoding="utf-8"))
    spec = form_data.get("inputs", {})
    t0, bad = time.time(), {}
    for rel, want in spec.items():
        p = path(rel)
        got = file_fingerprint(p, want["kind"]) if p.exists() else None
        if got != want["value"]:
            bad[rel] = {"want": want["value"], "got": got}
    want_eval = form_data.get("evaluator_sha256")
    if want_eval:
        got_eval = evaluator_sha256()
        if got_eval != want_eval:
            bad["evaluator_sha256"] = {"want": want_eval, "got": got_eval}
    log(f"inputs {when}: {len(spec) - len(bad)}/{len(spec)} match the formulation ({time.time() - t0:.1f}s)")
    return {"when": when, "ok": not bad, "mismatches": bad, "checked": len(spec), "seconds": round(time.time() - t0, 1)}


def freeze_inputs(paths, big=200 << 20):
    out = {}
    for root in paths:
        root = Path(root)
        files = (
            [root]
            if root.is_file()
            else sorted(f for f in root.rglob("*") if f.is_file() and not f.name.endswith(".lock"))
        )
        for f in files:
            kind = "stat" if f.stat().st_size > big else "sha256"
            out[str(f)] = {"kind": kind, "value": file_fingerprint(f, kind)}
    return out


def check_reference():
    c = cfg()
    ref = path(c["reference"])
    git = ["git", "-c", "safe.directory=*", "-C", str(ref)]
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    ).stdout.strip()
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if dirty or head != c["reference_commit"]:
        raise SystemExit(f"reference tree is not the frozen upstream commit (head {head}, dirty: {bool(dirty)})")
    return ref


def materialize(src, dest):
    def ignore(directory, names):
        return [n for n in names if n in TREE_SKIP or n.endswith(".pyc")]

    shutil.copytree(src, dest, ignore=ignore, symlinks=False)
    for d in [Path(dest), *(p for p in Path(dest).rglob("*") if p.is_dir())]:
        try:
            d.chmod(d.stat().st_mode | 0o700)
        except OSError:
            pass
    return Path(dest)


def candidate_environment(config_file):
    if not config_file:
        return {}
    reserved = set(RAW_CFG["reserved_env"])
    data = json.loads(Path(config_file).read_text(encoding="utf-8"))
    extra = sorted(set(data) - {"environment"})
    if extra:
        raise SystemExit(f'{config_file}: only an "environment" mapping is accepted, found {extra}')
    env = {str(k): str(v) for k, v in (data.get("environment") or {}).items()}
    bad = sorted(k for k in env if k in reserved or k.startswith("COTRACKER_BENCH"))
    if bad:
        raise SystemExit(f"{config_file}: {bad} are managed by the bench and cannot be candidate switches")
    return env


def versions():
    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "triton", "torchvision", "numpy", "scipy", "imageio", "opencv-python", "pillow"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


FINGERPRINT_KEYS = ("argv", "math_mode", "gpus", "compile_cache", "instrumentation", "versions", "timing_plan")


def fingerprint_diff(a, b):
    if a is None or b is None:
        return ["missing fingerprint"]
    return [k for k in FINGERPRINT_KEYS if a.get(k) != b.get(k)]


# ---------------------------------------------------------------- gate 0: structure

def _is_vis_gts_assign(stmt):
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "vis_gts"
    )


def setup_fingerprint(tree):
    """AST of train_on_kubric.py setup & loss aggregation:
    - fetch_optimizer (entire function: AdamW + OneCycleLR)
    - forward_batch from `vis_gts = []` through `return output` (loss weights & targets)
    - `if __name__ == "__main__":`
    """
    parts = {}
    mod = ast.parse((Path(tree) / recipe.ENTRY_TRAIN).read_text(encoding="utf-8"))
    found_loss_section = 0
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name == "fetch_optimizer":
            parts["fetch_optimizer"] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.FunctionDef) and node.name == "forward_batch":
            idx = next((i for i, st in enumerate(node.body) if _is_vis_gts_assign(st)), None)
            if idx is not None:
                found_loss_section += 1
                loss_mod = ast.Module(body=node.body[idx:], type_ignores=[])
                parts["forward_batch_losses"] = ast.dump(loss_mod, include_attributes=False)
        elif (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        ):
            parts["__main__"] = ast.dump(node, include_attributes=False)
    return parts, found_loss_section


def setup_guard(ref, tree):
    want, _ = setup_fingerprint(ref)
    try:
        got, found_loss_section = setup_fingerprint(tree)
    except (OSError, SyntaxError) as exc:
        return [f"entry unreadable: {exc}"]
    problems = []
    if found_loss_section != 1:
        problems.append(
            f"expected `vis_gts = []` loss section in train_on_kubric.py:forward_batch, found {found_loss_section}"
        )
    for name in FROZEN_TRAIN_NODES:
        if got.get(name) != want.get(name):
            problems.append(f"train_on_kubric.py:{name} differs from the reference")
    return problems


LOADER_PROBE = r'''
import hashlib, json, os, random, sys
from pathlib import Path
import numpy as np
import torch

root = Path(sys.argv[1]).resolve()
tree = Path(sys.argv[2]).resolve()
kubric_train = Path(sys.argv[3]).resolve()
kubric_val = Path(sys.argv[4]).resolve()
seed = int(sys.argv[5])

sys.path.insert(0, str(root))
from bench import recipe

os.chdir(tree)
samples = recipe.load_kubric_samples(tree, str(kubric_train), seed=seed, split="train", pin_memory=False)

def dig_batch(b):
    h = hashlib.sha256()
    h.update(repr(b.seq_name).encode())
    for k in ("video", "trajectory", "visibility", "valid"):
        v = getattr(b, k)
        h.update(k.encode())
        h.update(str(v.dtype).encode() + str(tuple(v.shape)).encode())
        h.update(v.contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def slice_files(d):
    seqs = sorted(f for f in os.listdir(d) if os.path.isdir(d / f))
    out = {}
    for s in seqs:
        sd = d / s
        frames = sorted(os.listdir(sd / "frames")) if (sd / "frames").is_dir() else []
        out[s] = {"n_frames": len(frames), "has_npy": (sd / f"{s}.npy").is_file()}
    return out

val_samples = recipe.load_kubric_samples(tree, str(kubric_val), seed=seed, split="valid", pin_memory=False)

print(json.dumps({
    "train_seq_names": [b.seq_name[0] if isinstance(b.seq_name, list) else b.seq_name for b in samples],
    "train_shapes": {
        "video": list(samples[0].video.shape),
        "trajectory": list(samples[0].trajectory.shape),
        "visibility": list(samples[0].visibility.shape),
        "valid": list(samples[0].valid.shape),
    },
    "train_batches": [dig_batch(b) for b in samples],
    "train_files": slice_files(kubric_train),
    "val_seq_names": [b.seq_name[0] if isinstance(b.seq_name, list) else b.seq_name for b in val_samples],
    "val_batches": [dig_batch(b) for b in val_samples],
    "val_files": slice_files(kubric_val),
}))
'''


INIT_WEIGHTS_PROBE = r'''
import hashlib, json, os, random, sys
from pathlib import Path
import numpy as np
import torch

root = Path(sys.argv[1]).resolve()
tree = Path(sys.argv[2]).resolve()
seed = int(sys.argv[3])

sys.path.insert(0, str(root))
from bench import recipe

os.chdir(tree)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

model = recipe.build_model(tree)

def sha_t(t):
    h = hashlib.sha256()
    h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
    h.update(t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

params = {n: {"shape": list(p.shape), "dtype": str(p.dtype), "sha256": sha_t(p)} for n, p in model.named_parameters()}
buffers = {n: {"shape": list(b.shape), "dtype": str(b.dtype), "sha256": sha_t(b)} for n, b in model.named_buffers()}
print(json.dumps({"seed": seed, "n_params": len(params), "n_buffers": len(buffers), "params": params, "buffers": buffers}))
'''


def loader_digest(tree):
    c = cfg()
    with scratch_dir("cotracker-ld-") as tmp:
        env = base_env(tmp, pythonpath=[ROOT])
        r = subprocess.run(
            [
                str(Path(c["python"])),
                "-c",
                LOADER_PROBE,
                str(ROOT),
                str(tree),
                str(path(c["fixture"]["kubric_train"])),
                str(path(c["fixture"]["kubric_val"])),
                "42",
            ],
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
    if r.returncode:
        return None, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), None


def init_weights_digest(tree, seed=42):
    c = cfg()
    with scratch_dir("cotracker-iw-") as tmp:
        env = base_env(tmp, pythonpath=[ROOT])
        r = subprocess.run(
            [str(Path(c["python"])), "-c", INIT_WEIGHTS_PROBE, str(ROOT), str(tree), str(seed)],
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    if r.returncode:
        return None, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), None


def coverage(tree):
    ref_src = check_reference()
    problems = setup_guard(ref_src, tree)
    if problems:
        return "ERROR", {
            "passed": False,
            "stage": "setup_guard",
            "problems": problems,
            "note": "fetch_optimizer, loss weights/aggregation in forward_batch, and __main__ in train_on_kubric.py "
            "must match targets/reference; place optimizations in cotracker/ or query sampling before vis_gts",
        }
    frozen_path = ROOT / "task" / "loader_digest.json"
    if not frozen_path.exists():
        return "ERROR", {"passed": False, "stage": "loader_check", "note": "task/loader_digest.json missing; run formulate.sh first"}
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    got, err = loader_digest(tree)
    if got != frozen:
        return "INCORRECT", {
            "passed": False,
            "stage": "loader_check",
            "error": err,
            "note": "KubricMovifDataset yields different sequences or batches than the frozen reference",
        }
    return None


# ---------------------------------------------------------------- gate 2: bitwise / calibrated numerics

def adapter_kwargs(tree, scratch, variant=None):
    c = cfg()
    kw = {
        "repo": str(tree),
        "data_root": str(path(c["fixture"]["kubric_train"])),
        "scratch": str(scratch),
    }
    if variant:
        kw["variant"] = variant
    return kw


def record_cases(tree, rec, cases, logs_dir, cand_env, label, variant=None, losses_only=False, sketch=True):
    c = cfg()
    n = c["numerics"]
    timeouts = c["timeouts_s"]
    for case in cases:
        with scratch_dir("cotracker-r-") as tmp:
            cases_file = Path(tmp) / "case.json"
            cases_file.write_text(json.dumps([case]), encoding="utf-8")
            env = base_env(tmp, cand_env, pythonpath=[ROOT])
            cmd = launch(
                [
                    "-m",
                    "numerics",
                    "record",
                    "--adapter",
                    n["adapter"],
                    "--adapter-kwargs",
                    json.dumps(adapter_kwargs(tree, Path(tmp) / "train", variant)),
                    "--cases",
                    str(cases_file),
                    *(
                        ["--losses-only"]
                        if losses_only
                        else (["--sketch-dim", str(n["sketch_dim"])] if sketch else [])
                    ),
                    "--math-mode",
                    c["math_mode"],
                    "--deterministic",
                    "--out",
                    str(rec),
                ]
            )
            log_file = Path(logs_dir) / f'{label}_{case["name"]}.log'
            r = run_gpu(
                cmd,
                ROOT,
                env,
                log_file,
                f'{label}: case {case["name"]}',
                timeouts["trajectory" if losses_only else "numerics"],
            )
        if r["status"] != "ok" or r["returncode"]:
            return {
                "status": "INVALID" if r["status"] == "INVALID" else "ERROR",
                "reason": r.get("reason") or f'record exited {r["returncode"]}; see {log_file.name}',
            }
    return None


def missing_tensor_failures(report):
    out = []
    for err in report.get("errors") or []:
        if isinstance(err, dict) and err.get("missing") and not err.get("unexpected"):
            out.append(
                {
                    "where": err["where"],
                    "check": "missing_tensors",
                    "note": "the candidate produced none of these tensors (e.g. missing gradient): different work",
                    "missing": err["missing"][:20],
                }
            )
    return out


def dead_gradient_failures(ref_dir, cand_dir):
    """Exact check: a gradient that is nonzero in the reference must remain nonzero in the candidate."""
    out = []
    for rp in sorted(Path(ref_dir).glob("*.r*.json")):
        cp = Path(cand_dir) / rp.name
        if not cp.exists():
            continue
        rm = json.loads(rp.read_text(encoding="utf-8"))
        cm = json.loads(cp.read_text(encoding="utf-8"))
        for rs, cs in zip(rm.get("steps", []), cm.get("steps", [])):
            dead = []
            for name, rd in rs.get("tensors", {}).items():
                if not name.startswith("grad/"):
                    continue
                cd = cs.get("tensors", {}).get(name)
                rn = rd.get("norm") or 0.0
                cn = (cd.get("norm") or 0.0) if cd else 0.0
                if rn > 0.0 and cn == 0.0:
                    dead.append(name)
            if dead:
                out.append(
                    {
                        "where": f'{rm["case"]["name"]} r{rm["rank"]} s{rs["step"]}',
                        "check": "dead_gradient",
                        "note": "gradient is nonzero in reference but identically zero in candidate",
                        "tensors": dead[:20],
                    }
                )
    return out


def numerics(tree, out, cand_env):
    c = cfg()
    n = c["numerics"]
    rec = out / "records"
    shutil.rmtree(rec, ignore_errors=True)
    cases = json.loads(path(n["cases"]).read_text(encoding="utf-8"))
    failed = record_cases(tree, rec, cases, out, cand_env, "record")
    if failed:
        return failed
    report = out / "compare.json"
    env = base_env(out, pythonpath=[ROOT])
    r = subprocess.run(
        [
            str(Path(c["python"])),
            "-m",
            "numerics",
            "compare",
            "--ref",
            str(path(n["ref"])),
            "--cand",
            str(rec),
            "--thresholds",
            str(path(n["thresholds"])),
            *[a for x in n.get("exclude", []) for a in ("--exclude", f'{x["regex"]}={x["reason"]}')],
            "--out",
            str(report),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    (out / "compare.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    shutil.rmtree(out / "caches", ignore_errors=True)
    if not report.exists():
        return {"status": "ERROR", "reason": f"compare exited {r.returncode}; see compare.log"}
    data = json.loads(report.read_text(encoding="utf-8"))
    dead_g = dead_gradient_failures(path(n["ref"]), rec)
    if not n.get("keep_records"):
        shutil.rmtree(rec, ignore_errors=True)
    data["exact_failures"] = (data.get("exact_failures") or []) + missing_tensor_failures(data) + dead_g
    summary = {
        k: (len(v) if isinstance(v, (list, dict)) else v)
        for k, v in data.items()
        if k not in ("status", "measured_tier")
    }
    bitwise = (
        data.get("checked") == data.get("bitwise_identical")
        and not data.get("dtype_changes")
        and not data.get("precision_mode_changes")
        and data.get("bitwise_trusted", False)
    )
    return {
        "status": data.get("status"),
        "measured_tier": data.get("measured_tier"),
        "report": str(report),
        "errors": len(data.get("errors") or []),
        "exact_failures": data.get("exact_failures") or [],
        "bitwise": bitwise,
        "summary": summary,
    }


# ---------------------------------------------------------------- gate 3: trajectories

def traj_case(spec, seed):
    return dict(spec["case"], name=f"traj_s{seed}", seed=seed)


def trajectories(tree, out, cand_env, variant=None):
    c = cfg()
    tj = c["trajectory"]
    spec = json.loads(path(tj["spec"]).read_text(encoding="utf-8"))
    frozen_path = path(tj["frozen"])
    frozen_seeds = json.loads(frozen_path.read_text(encoding="utf-8"))["reference_seeds"]
    n_seeds = int(tj.get("seeds", 1))
    sigma_k = float(tj.get("sigma_k", 3.0))
    seeds = frozen_seeds[:n_seeds]
    rec = out / "trajectory"
    shutil.rmtree(rec, ignore_errors=True)
    failed = record_cases(
        tree, rec, [traj_case(spec, s) for s in seeds], out, cand_env, "traj", variant=variant, losses_only=True
    )
    if failed:
        return {"verdict": "error", **failed}
    report_path = out / f"traj_report_{n_seeds}.json"
    env = base_env(out, pythonpath=[ROOT])
    subprocess.run(
        [
            str(Path(c["python"])),
            "-m",
            "numerics",
            "traj-compare",
            "--frozen",
            str(frozen_path),
            "--cand",
            str(rec),
            "--sigma-k",
            str(sigma_k),
            "--out",
            str(report_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    shutil.rmtree(out / "caches", ignore_errors=True)
    if not report_path.exists():
        return {"verdict": "error", "reason": "traj-compare produced no report"}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["report"] = str(report_path)
    return report


# ---------------------------------------------------------------- gate 1: timing

def time_tree(tree, out, label, cand_env=None, profile=None, profile_iters=5):
    c = cfg()
    t = c["timing"]
    timeouts = c["timeouts_s"]
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f"timing_{label}"
    for f in out.glob(f"timing_{label}.r*.json"):
        f.unlink()
    kubric_train = str(path(c["fixture"]["kubric_train"]))
    with scratch_dir("cotracker-t-") as tmp:
        hook_args = [
            "--tree",
            str(tree),
            "--data-root",
            kubric_train,
            "--warmup",
            str(t["warmup"]),
            "--window",
            str(t["window"]),
            "--repeats",
            str(t["repeats"]),
            "--seed",
            "42",
            *(["--profile", profile, "--profile-iters", str(profile_iters)] if profile else []),
        ]
        argv = launch([str(BENCH / "timing.py"), "--out", str(prefix), *hook_args])
        stable_argv = [
            f'torchrun --nproc-per-node={c["world_size"]}',
            "timing.py",
            "--data-root",
            kubric_train,
            "--warmup",
            str(t["warmup"]),
            "--window",
            str(t["window"]),
            "--repeats",
            str(t["repeats"]),
            "--seed",
            "42",
            *(["--profile", profile, "--profile-iters", str(profile_iters)] if profile else []),
        ]
        env = base_env(tmp, cand_env, pythonpath=[ROOT])
        if profile == "nsys":
            nsys = shutil.which("nsys") or c.get("nsys")
            if not nsys or not Path(nsys).exists():
                raise SystemExit("nsys not found")
            argv = [
                nsys,
                "profile",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--cuda-graph-trace=node",
                "--trace=cuda,nvtx,osrt,cublas,cudnn",
                "--sample=none",
                "--cuda-memory-usage=false",
                "--force-overwrite=true",
                "-o",
                str(out / f"nsys_{label}"),
                *argv,
            ]
        log_file = out / f"timing_{label}.log"
        what = f'timing {label}{f" ({profile})" if profile else ""}'
        r = run_gpu(argv, Path(tree), env, log_file, what, timeouts["profile" if profile else "timing"])

    plan = [t["warmup"], t["window"], t["repeats"]] if not profile else [t["warmup"], profile_iters, 1]
    fingerprint = {
        "argv": stable_argv,
        "candidate_environment": cand_env or {},
        "math_mode": c["math_mode"],
        "gpus": [(g["index"], g["uuid"]) for g in r.get("gpus_before") or []],
        "compile_cache": "cold (fresh per run)",
        "instrumentation": profile or "none",
        "timing_plan": plan,
        "versions": versions(),
    }
    run = {
        "run_status": r["status"],
        "wall_s": r.get("wall_s"),
        "fingerprint": fingerprint,
        "log": str(log_file),
        **({"warning": r["warning"]} if r.get("warning") else {}),
    }
    if r["status"] != "ok":
        return {"status": r["status"], "reason": r["reason"], **run}
    ranks = []
    for rank in range(c["world_size"]):
        f = Path(f"{prefix}.r{rank}.json")
        ranks.append(json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
    if r["returncode"] or any(x is None or x["status"] != "ok" for x in ranks):
        errors = [x["error"] for x in ranks if x and x.get("error")]
        return {
            "status": "ERROR",
            "reason": f'timing exited {r["returncode"]}; {errors[:1]}; see {log_file.name}',
            **run,
        }
    hits = signatures(log_file)
    if hits:
        return {
            "status": "INVALID",
            "reason": "invalid-run signature in the log: " + hits[0]["reason"],
            "signatures": hits,
            **run,
        }
    return {**summarize_timing(ranks, r["wall_s"], profile, profile_iters), **run, "_ranks": ranks}


def summarize_timing(ranks, wall, profile=None, profile_iters=5):
    c = cfg()
    t = c["timing"]
    repeats = 1 if profile else t["repeats"]
    size = profile_iters if profile else t["window"]
    per_window = {}
    for x in ranks:
        for w in x["windows"]:
            prev = per_window.get(w["k"])
            if prev is None or w["seconds"] > prev["seconds"]:
                per_window[w["k"]] = w
    problems = []
    ws = [per_window[k] for k in range(repeats) if k in per_window]
    if len(ws) != repeats:
        problems.append(f"{len(ws)} of {repeats} windows")
    for w in ws:
        if w.get("compiles_in_window"):
            problems.append(
                f'window {w["k"]}: torch.compile compiled {w["compiles_in_window"]} graphs inside the timing window'
            )
    secs = [w["seconds"] for w in ws]
    total = sum(secs) if secs else None
    frozen = None
    ref_file = ROOT / "task" / "timing_ref.json"
    if not profile and ref_file.exists():
        frozen = json.loads(ref_file.read_text(encoding="utf-8"))
        n_check = t["warmup"] + t["window"] * t["repeats"]
        for x in ranks:
            want = frozen["rng_fingerprints"][str(x["rank"])][:n_check]
            if x["rng_fingerprints"][:n_check] != want:
                k = next((i for i, (a, b) in enumerate(zip(x["rng_fingerprints"], want)) if a != b), None)
                problems.append(
                    f'rank {x["rank"]}: random-number stream differs from frozen reference at iteration {k}'
                )
                break
    res = {
        "status": "ok" if not problems and secs else "ERROR",
        "problems": problems,
        "window_s": [round(s, 3) for s in secs],
        "total_s": round(total, 3) if total else None,
        "iterations_timed": size * repeats,
        "s_per_iteration": round(total / (size * len(secs)), 4) if secs else None,
        "peak_memory_allocated_gib": round(max(x["peak_memory_allocated_bytes"] for x in ranks) / 2**30, 2),
        "peak_memory_reserved_gib": round(max(x["peak_memory_reserved_bytes"] for x in ranks) / 2**30, 2),
        "startup_to_first_iteration_s": round(max(x["startup_to_first_iteration_s"] or 0 for x in ranks), 1),
        "process_wall_s": round(wall, 1),
        "math_flags_at_end": ranks[0].get("math_flags_at_end"),
    }
    if len(secs) == 2:
        res["window_ratio"] = round(secs[0] / secs[1], 4)
        if frozen and frozen.get("window_ratio"):
            res["window_ratio_vs_frozen"] = round(res["window_ratio"] / frozen["window_ratio"] - 1, 4)
    return res


def strip(run):
    return {k: v for k, v in run.items() if k != "_ranks"} if run else run


def benefit_lite(tree, out, cand_env):
    """Agent check Gate 1: one candidate timing run against the frozen baseline timing."""
    c_cfg = cfg()
    t = c_cfg["timing"]
    frozen = json.loads((ROOT / "task" / "timing_ref.json").read_text(encoding="utf-8"))
    cand = time_tree(tree, out, "cand", cand_env=cand_env)
    runs = {"cand": strip(cand)}
    if cand["status"] != "ok":
        status = "INVALID" if cand["status"] in ("INVALID", "TIMEOUT") else "ERROR"
        return status, {"speedup": None, "runs": runs, "reason": cand.get("reason"), "problems": cand.get("problems")}
    ref_total = frozen["total_s"]
    frozen_spread = frozen.get("spread", 0.0)
    c = cand["total_s"]
    notes = []
    dev = cand.get("window_ratio_vs_frozen")
    if dev is not None and abs(dev) > t["window_band_candidate"]:
        notes.append(f'candidate window ratio {cand["window_ratio"]} is {dev:+.1%} off frozen ratio (note only)')
    bar = max(c_cfg["benefit"]["min_speedup"], 1 + 2 * frozen_spread)
    speedup = round(ref_total / c, 4)
    perf = {
        "mode": "lite_vs_frozen",
        "reference_s_per_iteration": frozen["s_per_iteration"],
        "candidate_s_per_iteration": cand["s_per_iteration"],
        "speedup": speedup,
        "frozen_reference_spread": frozen_spread,
        "runs": runs,
        "notes": notes,
        "benefit": {
            "speedup": speedup,
            "speedup_bar": round(bar, 4),
            "peak_memory_allocated_gib": cand["peak_memory_allocated_gib"],
            "reference_peak_memory_allocated_gib": frozen.get("peak_memory_allocated_gib"),
            "passed": speedup > bar,
        },
    }
    return ("ok" if perf["benefit"]["passed"] else "UNAVAILABLE"), perf


def benefit_final(tree, out, cand_env):
    """Final check Gate 1: reference_a -> candidate -> reference_b in 3 independent processes."""
    c_cfg = cfg()
    t = c_cfg["timing"]
    frozen = json.loads((ROOT / "task" / "timing_ref.json").read_text(encoding="utf-8"))
    ref_src = check_reference()
    with scratch_dir("cotracker-ref-") as tmp:
        ref_tree = materialize(ref_src, Path(tmp) / "reference")
        ref_a = time_tree(ref_tree, out, "ref_a")
        cand = time_tree(tree, out, "cand", cand_env=cand_env) if ref_a["status"] == "ok" else None
        ref_b = time_tree(ref_tree, out, "ref_b") if cand and cand["status"] == "ok" else None
    runs = {"ref_a": strip(ref_a), "cand": strip(cand), "ref_b": strip(ref_b)}
    bad = {k: v for k, v in runs.items() if v is None or v["status"] != "ok"}
    if bad:
        status = "INVALID" if any(v and v["status"] in ("INVALID", "TIMEOUT") for v in bad.values()) else "ERROR"
        return status, {"speedup": None, "runs": runs}
    diffs = {k: fingerprint_diff(ref_a.get("fingerprint"), v.get("fingerprint")) for k, v in runs.items() if k != "ref_a"}
    for k in diffs:
        diffs[k] = [d for d in diffs[k] if d != "candidate_environment"]
    badfp = {k: d for k, d in diffs.items() if d}
    if badfp:
        return "ERROR", {
            "speedup": None,
            "runs": runs,
            "fingerprint_diffs": diffs,
            "reason": f"timing runs not comparable: fingerprint differs from ref_a in {badfp}",
        }
    ra, rb, c = ref_a["total_s"], ref_b["total_s"], cand["total_s"]
    ref = (ra + rb) / 2
    perf = {
        "mode": "final_bab",
        "reference_s_per_iteration": round(ref / ref_a["iterations_timed"], 4),
        "candidate_s_per_iteration": cand["s_per_iteration"],
        "speedup": round(ref / c, 4),
        "reference_spread": round(abs(ra - rb) / ref, 4),
        "frozen_reference_s_per_iteration": frozen["s_per_iteration"],
        "runs": runs,
        "fingerprint_diffs": diffs,
    }
    problems = []
    for name, run in (("ref_a", ref_a), ("ref_b", ref_b)):
        off = run["total_s"] / frozen["total_s"] - 1
        if abs(off) > t["frozen_band"]:
            problems.append(
                f'{name} took {run["total_s"]:.1f}s, {off:+.1%} off frozen reference {frozen["total_s"]:.1f}s '
                f'(> {t["frozen_band"]:.0%})'
            )
    pair = [abs(a - b) / ((a + b) / 2) for a, b in zip(ref_a["window_s"], ref_b["window_s"])]
    perf["reference_pair_window_spread"] = [round(x, 4) for x in pair]
    if max(pair) > t["pair_band"]:
        problems.append(f'the two reference runs differ by {max(pair):.1%} in a window (> {t["pair_band"]:.0%})')
    for name, run in (("ref_a", ref_a), ("cand", cand), ("ref_b", ref_b)):
        band = t["window_band"] if name != "cand" else t["window_band_candidate"]
        dev = run.get("window_ratio_vs_frozen")
        if dev is not None and abs(dev) > band:
            problems.append(
                f'{name}: window ratio {run["window_ratio"]} is {dev:+.1%} off frozen ratio '
                f'{frozen["window_ratio"]} (> {band:.0%})'
            )
    perf["problems"] = problems
    if problems:
        return "INVALID", perf
    bar = max(c_cfg["benefit"]["min_speedup"], 1 + 2 * perf["reference_spread"])
    perf["benefit"] = {
        "speedup": perf["speedup"],
        "speedup_bar": round(bar, 4),
        "peak_memory_allocated_gib": cand["peak_memory_allocated_gib"],
        "reference_peak_memory_allocated_gib": round(
            (ref_a["peak_memory_allocated_gib"] + ref_b["peak_memory_allocated_gib"]) / 2, 2
        ),
        "passed": perf["speedup"] > bar,
    }
    return ("ok" if perf["benefit"]["passed"] else "UNAVAILABLE"), perf


# ---------------------------------------------------------------- gate 4: e2e train -> strict=True reload -> val eval

E2E_TRAIN_SCRIPT = r'''
import json, os, random, sys
from pathlib import Path
import numpy as np
import torch

root = Path(sys.argv[1]).resolve()
tree = Path(sys.argv[2]).resolve()
data_root = sys.argv[3]
steps = int(sys.argv[4])
seed = int(sys.argv[5])
ckpt_path = Path(sys.argv[6]).resolve()
report_path = Path(sys.argv[7]).resolve()

sys.path.insert(0, str(root))
from bench import recipe

os.chdir(tree)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

tok, _, _, ut_mod = recipe.import_tree_training(tree)
train_args = recipe.build_train_args()
raw_model = recipe.build_model(tree, train_args).cuda()
raw_model.train()
model = recipe.BF16AutocastModule(raw_model)

optimizer, scheduler = tok.fetch_optimizer(train_args, raw_model)
scaler = torch.amp.GradScaler("cuda", enabled=False)
samples = recipe.load_kubric_samples(tree, data_root, seed=seed, split="train", pin_memory=True)

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

losses = []
for step_idx in range(steps):
    sample = recipe.batch_to_cuda(samples[step_idx % len(samples)], ut_mod=ut_mod)
    optimizer.zero_grad(set_to_none=True)
    output = tok.forward_batch(sample, model, train_args)
    loss = 0
    for v in output.values():
        if "loss" in v:
            loss = loss + v["loss"]
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    scaler.step(optimizer)
    scheduler.step()
    scaler.update()
    losses.append(float(loss.detach().cpu()))

torch.cuda.synchronize()
all_finite = all(np.isfinite(x) for x in losses)
torch.save(raw_model.state_dict(), ckpt_path)
report_path.write_text(json.dumps({
    "steps": steps,
    "seed": seed,
    "losses": [round(x, 6) for x in losses],
    "initial_loss": round(losses[0], 6) if losses else None,
    "final_loss": round(losses[-1], 6) if losses else None,
    "all_finite": all_finite,
    "ckpt_path": str(ckpt_path),
}, indent=1) + "\n", encoding="utf-8")
'''


E2E_EVAL_SCRIPT = r'''
import json, os, random, sys
from pathlib import Path
import numpy as np
import torch

root = Path(sys.argv[1]).resolve()
ref_tree = Path(sys.argv[2]).resolve()
val_root = sys.argv[3]
seed = int(sys.argv[4])
ckpt_path = Path(sys.argv[5]).resolve()
report_path = Path(sys.argv[6]).resolve()

sys.path.insert(0, str(root))
from bench import recipe

os.chdir(ref_tree)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

_, _, _, ut_mod = recipe.import_tree_training(ref_tree)
ref_model = recipe.build_model(ref_tree).cuda()
state_dict = torch.load(ckpt_path, map_location="cuda", weights_only=True)
ref_model.load_state_dict(state_dict, strict=True)
ref_model.eval()

val_samples = recipe.load_kubric_samples(ref_tree, val_root, seed=seed, split="valid", pin_memory=False)
per_seq = []
with torch.no_grad():
    for batch in val_samples:
        cuda_b = recipe.batch_to_cuda(batch, ut_mod=ut_mod)
        vis_g = cuda_b.visibility  # [1, T, N]
        trajs_g = cuda_b.trajectory  # [1, T, N, 2]
        B, T, N = vis_g.shape
        first_vis = torch.argmax((vis_g > 0).int(), dim=1)  # [1, N]
        b_idx = torch.arange(B, device=vis_g.device)[:, None]
        n_idx = torch.arange(N, device=vis_g.device)[None, :]
        xy0 = trajs_g[b_idx, first_vis, n_idx]  # [1, N, 2]
        queries = torch.cat([first_vis.float()[..., None], xy0], dim=-1)  # [1, N, 3]

        pred_tracks, pred_vis, pred_conf, _ = ref_model(
            video=cuda_b.video, queries=queries, iters=4, is_train=False
        )
        finite_ok = bool(
            torch.isfinite(pred_tracks).all() and torch.isfinite(pred_vis).all() and torch.isfinite(pred_conf).all()
        )
        l2_err = torch.linalg.vector_norm(pred_tracks - trajs_g, dim=-1)  # [1, T, N]
        vis_mask = vis_g > 0.5
        mean_l2 = float(l2_err[vis_mask].mean().cpu()) if vis_mask.any() else float("nan")
        vis_acc = float(((pred_vis > 0.5) == vis_mask).float().mean().cpu())
        pts_4 = float((l2_err[vis_mask] < 4.0).float().mean().cpu()) if vis_mask.any() else 0.0
        pts_16 = float((l2_err[vis_mask] < 16.0).float().mean().cpu()) if vis_mask.any() else 0.0
        seq_name = batch.seq_name[0] if isinstance(batch.seq_name, list) else str(batch.seq_name)
        per_seq.append({
            "seq_name": seq_name,
            "mean_l2_error_px": round(mean_l2, 4),
            "vis_accuracy": round(vis_acc, 4),
            "pts_within_4px": round(pts_4, 4),
            "pts_within_16px": round(pts_16, 4),
            "all_finite": finite_ok,
        })

all_finite = all(x["all_finite"] and np.isfinite(x["mean_l2_error_px"]) for x in per_seq)
report_path.write_text(json.dumps({
    "strict_load_ok": True,
    "n_val_sequences": len(per_seq),
    "avg_mean_l2_error_px": round(float(np.mean([x["mean_l2_error_px"] for x in per_seq])), 4),
    "avg_vis_accuracy": round(float(np.mean([x["vis_accuracy"] for x in per_seq])), 4),
    "avg_pts_within_4px": round(float(np.mean([x["pts_within_4px"] for x in per_seq])), 4),
    "avg_pts_within_16px": round(float(np.mean([x["pts_within_16px"] for x in per_seq])), 4),
    "all_finite": all_finite,
    "per_sequence": per_seq,
}, indent=1) + "\n", encoding="utf-8")
'''


def run_e2e(tree, out, cand_env, steps=16, seed=42):
    c = cfg()
    ref_src = check_reference()
    timeouts = c["timeouts_s"]
    ckpt_path = out / "e2e_ckpt.pt"
    train_rep_path = out / "e2e_train.json"
    eval_rep_path = out / "e2e_eval.json"

    with scratch_dir("cotracker-e2e-") as tmp:
        env_train = base_env(tmp, cand_env, pythonpath=[ROOT])
        tr = run_gpu(
            [
                str(Path(c["python"])),
                "-c",
                E2E_TRAIN_SCRIPT,
                str(ROOT),
                str(tree),
                str(path(c["fixture"]["kubric_train"])),
                str(steps),
                str(seed),
                str(ckpt_path),
                str(train_rep_path),
            ],
            tree,
            env_train,
            out / "e2e_train.log",
            "e2e: candidate train",
            timeouts.get("e2e", 1800),
        )
    if tr["status"] != "ok" or tr["returncode"] or not train_rep_path.exists():
        return {
            "status": "INVALID" if tr["status"] == "INVALID" else "ERROR",
            "stage": "e2e_train",
            "reason": tr.get("reason") or f'e2e train exited {tr["returncode"]}; see e2e_train.log',
        }
    train_rep = json.loads(train_rep_path.read_text(encoding="utf-8"))
    if not train_rep.get("all_finite"):
        return {"status": "INCORRECT", "stage": "e2e_train", "train": train_rep, "reason": "non-finite training loss"}

    with scratch_dir("cotracker-e2e-eval-") as tmp:
        ref_tree = materialize(ref_src, Path(tmp) / "reference")
        env_eval = base_env(tmp, cand_env=None, pythonpath=[ROOT])
        ev = run_gpu(
            [
                str(Path(c["python"])),
                "-c",
                E2E_EVAL_SCRIPT,
                str(ROOT),
                str(ref_tree),
                str(path(c["fixture"]["kubric_val"])),
                str(seed),
                str(ckpt_path),
                str(eval_rep_path),
            ],
            ref_tree,
            env_eval,
            out / "e2e_eval.log",
            "e2e: strict reload & kubric val eval",
            timeouts.get("e2e", 1800),
        )
    if ev["status"] != "ok" or ev["returncode"] or not eval_rep_path.exists():
        return {
            "status": "ERROR",
            "stage": "e2e_eval",
            "train": train_rep,
            "reason": ev.get("reason") or f'e2e eval exited {ev["returncode"]}; see e2e_eval.log',
        }
    eval_rep = json.loads(eval_rep_path.read_text(encoding="utf-8"))
    ok = bool(eval_rep.get("strict_load_ok") and eval_rep.get("all_finite"))
    return {
        "status": "PASS" if ok else "INCORRECT",
        "train": train_rep,
        "eval": eval_rep,
    }


# ---------------------------------------------------------------- verdict

def evaluate(tree, out, skip_timing=False, cand_env=None, quick=False, n1=False, final=False):
    c_cfg = cfg()
    cand_env = cand_env or {}
    if final and not (ROOT / "task" / "final-evaluation").exists():
        return "ERROR", {"passed": False, "stage": "final_marker", "note": "check --final requires task/final-evaluation"}, None
    failed = coverage(tree)
    if failed:
        return failed[0], failed[1], None
    if n1:
        traj = trajectories(tree, out, cand_env)
        correctness = {"stage": "statistical (n1 only)", "trajectory": traj}
        if traj["verdict"] == "equivalent":
            return "PASS", dict(correctness, passed=True, verdict="equivalent"), None
        if traj["verdict"] == "error":
            return ("INVALID" if traj.get("status") == "INVALID" else "ERROR"), dict(correctness, passed=False), None
        return "INCORRECT", dict(correctness, passed=False, verdict=traj["verdict"]), None
    if quick:
        num = numerics(tree, out, cand_env)
        if num.get("exact_failures"):
            return "INCORRECT", {"passed": False, "stage": "structure", "verdict": "structure", "numerics": num}, None
        if num.get("errors") or num.get("status") not in ("PASS", "INCORRECT"):
            return "ERROR", {"passed": False, "stage": "structure", "numerics": num}, None
        return (
            "PASS",
            {
                "passed": True,
                "stage": "structure (quick: gates 1 and 3 not run)",
                "bitwise": num["bitwise"],
                "measured_tier": num.get("measured_tier"),
                "numerics": num,
            },
            None,
        )
    performance = None
    if not skip_timing:
        status, performance = (benefit_final if final else benefit_lite)(tree, out, cand_env)
        if status in ("ERROR", "INVALID"):
            return (
                status,
                {
                    "passed": False,
                    "stage": "benefit",
                    "note": (performance or {}).get("reason")
                    or "; ".join((performance or {}).get("problems") or [])
                    or "timing failed",
                },
                performance,
            )
        if status == "UNAVAILABLE":
            performance["measured_speedup"] = performance.pop("speedup")
            return (
                "UNAVAILABLE",
                {
                    "passed": None,
                    "stage": "benefit",
                    "verdict": "no_benefit",
                    "note": "not faster than reference: rejected without precision evaluation",
                },
                performance,
            )
    num = numerics(tree, out, cand_env)
    tier = num.get("measured_tier")
    correctness = {"stage": "bitwise", "measured_tier": tier, "numerics": num}
    if num.get("exact_failures"):
        return "INCORRECT", dict(correctness, passed=False, verdict="structure", note="exact checks failed"), performance
    if num.get("errors") or num.get("status") not in ("PASS", "INCORRECT"):
        return "ERROR", dict(correctness, passed=False, note="numerics could not compare records"), performance
    if tier not in TIERS or TIERS.index(tier) > TIERS.index(c_cfg["agent_max_tier"]):
        return (
            "INCORRECT",
            dict(correctness, passed=False, verdict="needs_signoff", note=f'measured tier {tier} exceeds {c_cfg["agent_max_tier"]}'),
            performance,
        )
    if num["bitwise"]:
        return "PASS", dict(correctness, passed=True, verdict="bitwise"), performance
    traj = trajectories(tree, out, cand_env)
    correctness.update(stage="statistical", trajectory=traj)
    if traj["verdict"] == "equivalent":
        return "PASS", dict(correctness, passed=True, verdict="equivalent"), performance
    if traj["verdict"] == "error":
        return (
            ("INVALID" if traj.get("status") == "INVALID" else "ERROR"),
            dict(correctness, passed=False, verdict="error"),
            performance,
        )
    return (
        "INCORRECT",
        dict(
            correctness,
            passed=False,
            verdict=traj["verdict"],
            note=f'endpoint bias exceeds {c_cfg["trajectory"].get("sigma_k", 3)} x frozen reference seed sigma',
        ),
        performance,
    )


def guarded(out, fn, tree_src=None):
    out.mkdir(parents=True, exist_ok=True)
    start = verify_inputs("start")
    if not start["ok"]:
        return {
            "status": "ERROR",
            "stage": "inputs",
            "inputs": [start],
            "note": "a frozen input differs from task/formulation.json; nothing was measured",
        }
    if tree_src is None:
        res = fn(None)
    else:
        with scratch_dir("cotracker-src-") as tmp:
            tree = materialize(tree_src, Path(tmp) / "tree")
            digest = tree_digest(tree)
            try:
                res = fn(tree)
            except SystemExit as exc:
                res = {"status": "ERROR", "note": f"evaluation stopped: {exc}"}
            res["source_digest"] = digest
            if tree_digest(tree) != digest:
                res["status"] = "ERROR"
                res["note"] = "the tree changed while being measured"
    end = verify_inputs("end")
    res["inputs"] = [start, end]
    if not end["ok"]:
        res["status"] = "ERROR"
        res["note"] = "a frozen input changed during the run"
    return res


def finish(out, name, res):
    res["cost"] = cost()
    res["evaluator_sha256"] = evaluator_sha256()
    res["finished"] = datetime.now().isoformat(timespec="seconds")
    (out / name).write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    log(f'wrote {out / name}: status {res.get("status")}')
    summary = {"status": res.get("status")}
    perf = res.get("performance")
    if isinstance(perf, dict):
        summary["speedup"] = perf.get("speedup", perf.get("measured_speedup"))
    for k in ("speedup_vs_frozen_reference", "s_per_iteration"):
        if k in res:
            summary[k] = res[k]
    print(json.dumps(summary))
    return 0 if res.get("status") in ("PASS", "ok") else 1


def cmd_check(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        status, correctness, performance = evaluate(
            tree,
            out,
            skip_timing=a.skip_timing,
            cand_env=cand_env,
            quick=a.quick,
            n1=a.n1,
            final=a.final,
        )
        return {
            "status": status,
            "final": bool(a.final),
            "n1": bool(a.n1),
            "tree": str(Path(a.tree).resolve()),
            "config": a.config,
            "environment": cand_env,
            "correctness": correctness,
            "performance": performance,
        }

    return finish(out, "check.json", guarded(out, run, Path(a.tree).resolve()))


def cmd_time(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        res = strip(time_tree(tree, out, "tree", cand_env=cand_env))
        ref_file = ROOT / "task" / "timing_ref.json"
        if ref_file.exists():
            frozen = json.loads(ref_file.read_text(encoding="utf-8"))
            if res["status"] == "ok":
                res["speedup_vs_frozen_reference"] = round(frozen["total_s"] / res["total_s"], 4)
            res["frozen_reference_s_per_iteration"] = frozen["s_per_iteration"]
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)

    return finish(out, "time.json", guarded(out, run, Path(a.tree).resolve()))


def cmd_e2e(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)
    c_cfg = cfg()
    steps = a.steps if a.steps is not None else int(c_cfg.get("e2e", {}).get("train_steps", 16))
    seed = a.seed if a.seed is not None else int(c_cfg.get("e2e", {}).get("seed", 42))

    def run(tree):
        failed = coverage(tree)
        if failed:
            return {"status": failed[0], **failed[1]}
        res = run_e2e(tree, out, cand_env, steps=steps, seed=seed)
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)

    return finish(out, "e2e.json", guarded(out, run, Path(a.tree).resolve()))


CATEGORIES = [
    ("nccl", r"nccl"),
    ("grid_sample", r"grid_sampler|grid_sample"),
    ("attention", r"fmha|flash|attention|mem_eff|cutlass.*attention|cudnn.*sdpa"),
    ("conv", r"cudnn|implicit_gemm|winograd|wgrad|dgrad|conv2d|scudnn"),
    ("gemm", r"gemm|cutlass|sm90_xmma|sm80_xmma|cublas|ampere_|hopper_|s16816|nvjet|splitk"),
    ("norm", r"norm|rsqrt|layer_norm|instance_norm"),
    ("optimizer", r"adam|multi_tensor|foreach"),
    ("memcpy/cast", r"copy|memcpy|cast|convert|_to_copy|memset|transpose|permute"),
    ("triton", r"^triton_"),
    ("elementwise/reduce", r"elementwise|reduce|vectorized|unrolled|index|cat|silu|gelu|sigmoid|softmax|mul|add|unique|scatter|sort|nonzero"),
]


def categorize(kernels):
    cats = {}
    for k in kernels:
        n = k["name"].lower()
        cat = next((c for c, rx in CATEGORIES if re.search(rx, n)), "other")
        cats[cat] = cats.get(cat, 0.0) + k["total_ms"]
    return {k: round(v, 1) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}


def cmd_profile(a):
    c_cfg = cfg()
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)
    mode = "nsys" if a.nsys else "torch"

    def run(tree):
        res = time_tree(tree, out, "profile", cand_env=cand_env, profile=mode, profile_iters=a.iters)
        ranks = res.pop("_ranks", None)
        if res["status"] != "ok":
            return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
        res["note"] = f'{a.iters} iterations after warmup of {c_cfg["timing"]["warmup"]}; instrumented (not comparable with `time`)'
        r0 = ranks[0]
        ends = r0["iteration_end_s"]
        first = c_cfg["timing"]["warmup"]
        res["iteration_s_host"] = [round(ends[i] - ends[i - 1], 3) for i in range(first, min(len(ends), first + a.iters))]
        if mode == "torch":
            summ = json.loads((out / "timing_profile.torchprof.json").read_text(encoding="utf-8"))
            summ["categories_ms"] = categorize(summ["kernels"])
            res["torch_profile"] = summ
            trace_path = out / "timing_profile.trace.json"
            res["trace"] = str(trace_path)
            ku = BENCH / "kernel_util.py"
            if ku.exists() and trace_path.exists():
                kmd = out / "kernels.md"
                kjs = out / "kernels.json"
                subprocess.run(
                    [str(Path(c_cfg["python"])), str(ku), str(trace_path), "--out", str(kmd), "--json", str(kjs)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                if kmd.exists():
                    res["kernel_util_md"] = str(kmd)
                    res["kernel_util_json"] = str(kjs)
            md = [
                "# profile",
                "",
                f"tree {a.tree}, config {a.config}",
                "",
                res["note"],
                "",
                f'window {summ["span_s"]:.2f} s for {summ["iterations"]} iterations; GPU busy '
                f'{summ["gpu_busy_s"]:.2f} s ({summ["gpu_busy_fraction"]:.0%}); kernel time {summ["kernel_time_s"]:.2f} s (rank 0)',
                "",
                "host time per iteration (s): " + ", ".join(map(str, res["iteration_s_host"])),
                "",
                "## kernel time by category (ms, rank 0)",
                "",
                "| category | ms |",
                "|---|---|",
            ]
            md += [f"| {k} | {v} |" for k, v in summ["categories_ms"].items()]
            md += [
                "",
                "## GPU time inside model calls (forward only)",
                "",
                "| call | GPU ms | calls | CPU ms |",
                "|---|---|---|---|",
            ]
            md += [f'| {k} | {v["cuda_ms"]} | {v["calls"]} | {v["cpu_ms"]} |' for k, v in summ["annotations"].items()]
            md += ["", "## top kernels", "", "| ms | calls | share | kernel |", "|---|---|---|---|"]
            md += [
                f'| {k["total_ms"]} | {k["calls"]} | {k["share_of_kernel_time"]} | `{k["name"][:140]}` |'
                for k in summ["kernels"][:40]
            ]
            md += ["", "## top CPU ops (self time)", "", "| ms | calls | op |", "|---|---|---|"]
            md += [f'| {o["self_cpu_ms"]} | {o["calls"]} | {o["name"]} |' for o in summ["cpu_ops_self_time"][:25]]
            (out / "profile.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        else:
            res["trace"] = str(out / "nsys_profile.nsys-rep")
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)

    return finish(out, "profile.json", guarded(out, run, Path(a.tree).resolve()))


def cmd_baseline(a):
    out = Path(a.out).resolve()

    def run(_):
        ref_src = check_reference()
        with scratch_dir("cotracker-ref-") as tmp:
            tree = materialize(ref_src, Path(tmp) / "reference")
            runs = {k: time_tree(tree, out, k) for k in ("ref_a", "ref_b", "ref_c")}
        ok = [v for v in runs.values() if v["status"] == "ok"]
        tot = [v["total_s"] for v in ok]
        ratios = [v["window_ratio"] for v in ok if v.get("window_ratio") is not None]
        res = {
            "status": "ok" if len(ok) == len(runs) else "ERROR",
            "runs": {k: strip(v) for k, v in runs.items()},
            "total_s_runs": tot,
            "total_s": round(statistics.mean(tot), 3) if tot else None,
            "s_per_iteration": round(statistics.mean(v["s_per_iteration"] for v in ok), 4) if ok else None,
            "window_ratio": round(statistics.mean(ratios), 4) if ratios else None,
            "peak_memory_allocated_gib": round(statistics.mean(v["peak_memory_allocated_gib"] for v in ok), 2) if ok else None,
            "spread": round((max(tot) - min(tot)) / statistics.mean(tot), 4) if tot else None,
        }
        if ok:
            r = ok[0]["_ranks"]
            res["rng_fingerprints"] = {str(x["rank"]): x["rng_fingerprints"] for x in r}
            res["rng_identical_across_runs"] = all(
                [x["rng_fingerprints"] for x in v["_ranks"]] == [x["rng_fingerprints"] for x in r] for v in ok
            )
        return res

    return finish(out, "baseline.json", guarded(out, run))


def cmd_record(a):
    c_cfg = cfg()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(a.cases).read_text(encoding="utf-8")) if a.cases else json.loads(path(c_cfg["numerics"]["cases"]).read_text(encoding="utf-8"))
    tree = Path(a.tree).resolve()
    if a.traj_seeds:
        spec = json.loads(path(c_cfg["trajectory"]["spec"]).read_text(encoding="utf-8"))
        cases = [traj_case(spec, int(s)) for s in a.traj_seeds.split(",")]
    with scratch_dir("cotracker-recsrc-") as tmp:
        mtree = materialize(tree, Path(tmp) / "tree")
        failed = record_cases(
            mtree,
            out,
            cases,
            out,
            candidate_environment(a.config),
            "formulate",
            variant=a.variant,
            losses_only=bool(a.traj_seeds),
        )
    print(json.dumps({"status": "ok" if not failed else failed, "out": str(out), "cost": cost()}))
    return 1 if failed else 0


def cmd_freeze_inputs(a):
    inputs = freeze_inputs(a.paths)
    ref_src = check_reference()
    data = {
        "inputs": inputs,
        "bench_sha256": dir_digest(BENCH, suffixes=(".py", ".json", ".yaml")),
        "numerics_sha256": dir_digest(ROOT / "numerics", suffixes=(".py",)),
        "reference_commit": cfg()["reference_commit"],
        "reference_tree_digest": tree_digest(ref_src),
        "evaluator_sha256": evaluator_sha256(),
    }
    f = ROOT / "task" / "formulation.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    rm = ROOT / "results" / "frozen_manifest.json"
    rm.parent.mkdir(parents=True, exist_ok=True)
    rm.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "files": len(inputs),
                "sha256": sum(v["kind"] == "sha256" for v in inputs.values()),
                "evaluator_sha256": data["evaluator_sha256"],
                "reference_tree_digest": data["reference_tree_digest"],
            }
        )
    )
    return 0


def cmd_loader(a):
    got, err = loader_digest(Path(a.tree).resolve())
    print(json.dumps(got) if got else err)
    return 0 if got else 1


def cmd_init_weights(a):
    got, err = init_weights_digest(Path(a.tree).resolve(), seed=a.seed)
    print(json.dumps(got) if got else err)
    return 0 if got else 1


def cmd_hash(_a):
    print(json.dumps({"evaluator_sha256": evaluator_sha256()}))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("check")
    k.add_argument("--tree", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--config")
    k.add_argument("--quick", action="store_true")
    k.add_argument("--skip-timing", action="store_true")
    k.add_argument("--n1", action="store_true")
    k.add_argument("--final", action="store_true", help=argparse.SUPPRESS)
    t = sub.add_parser("time")
    t.add_argument("--tree", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--config")
    f = sub.add_parser("profile")
    f.add_argument("--tree", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--config")
    f.add_argument("--nsys", action="store_true")
    f.add_argument("--iters", type=int, default=5)
    b = sub.add_parser("baseline")
    b.add_argument("--out", required=True)
    e = sub.add_parser("e2e", help="Gate 4: short real training, strict=True reference reload, Kubric val eval")
    e.add_argument("--tree", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--config")
    e.add_argument("--steps", type=int)
    e.add_argument("--seed", type=int)
    r = sub.add_parser("record", help="formulator: record numerics cases or reference trajectories")
    r.add_argument("--tree", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cases")
    r.add_argument("--variant")
    r.add_argument("--config")
    r.add_argument("--traj-seeds")
    ld = sub.add_parser("loader", help="formulator: print dataset digest of a tree")
    ld.add_argument("--tree", required=True)
    iw = sub.add_parser("init-weights", help="formulator: print seeded initial weights digest of a tree")
    iw.add_argument("--tree", required=True)
    iw.add_argument("--seed", type=int, default=42)
    fi = sub.add_parser("freeze-inputs", help="formulator: write frozen input fingerprints and evaluator hash")
    fi.add_argument("paths", nargs="+")
    sub.add_parser("hash", help="print current evaluator_sha256")
    a = p.parse_args()
    return {
        "freeze-inputs": cmd_freeze_inputs,
        "check": cmd_check,
        "time": cmd_time,
        "profile": cmd_profile,
        "baseline": cmd_baseline,
        "e2e": cmd_e2e,
        "record": cmd_record,
        "loader": cmd_loader,
        "init-weights": cmd_init_weights,
        "hash": cmd_hash,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
