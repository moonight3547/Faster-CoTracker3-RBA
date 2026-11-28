"""Iteration timing and profiling of CoTracker3 Offline training (bench/timing.py).

Run under `torchrun` with `<tree>` as working directory:

  torchrun --nnodes=1 --nproc-per-node=<world_size> <bench>/timing.py \
      --tree <tree> --data-root <kubric_train> --out <prefix> \
      --warmup 10 --window 15 --repeats 2 --seed 42

Preloads all sorted Kubric sequences into CPU pinned memory BEFORE warmup so disk I/O
variance is eliminated, then times the full training step:
  optimizer.zero_grad(set_to_none=True)
  -> forward_batch (query sampling + bf16 autocast model(...) + 4 FP32 losses)
  -> loss.backward()
  -> clip_grad_norm_(1.0)
  -> optimizer.step()
  -> scheduler.step()

Synchronizes CUDA ONLY at window boundaries and records per-step host RNG fingerprints.
"""
import argparse
import hashlib
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

BENCH = Path(__file__).resolve().parent
if str(BENCH.parent) not in sys.path:
    sys.path.insert(0, str(BENCH.parent))

from bench import recipe  # noqa: E402

T_START = time.perf_counter()


def compile_count():
    """Graphs torch.compile has compiled so far in this process (0 if dynamo never imported)."""
    utils = sys.modules.get("torch._dynamo.utils")
    if utils is None:
        return 0
    return utils.counters["stats"]["unique_graphs"] + utils.counters["aot_autograd"]["total"]


def rng_fingerprint():
    h = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_initialized():
        h.update(torch.cuda.get_rng_state().numpy().tobytes())
    h.update(repr(random.getstate()).encode())
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    h.update(keys.tobytes() + repr((kind, pos, has_gauss, cached)).encode())
    return h.hexdigest()[:16]


class StopTiming(BaseException):
    """BaseException so `except Exception` in training code cannot swallow it."""


def kill_descendants():
    children = {}
    if not os.path.isdir("/proc"):
        return 0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(d))
    stack, found = [os.getpid()], []
    while stack:
        for c in children.get(stack.pop(), []):
            found.append(c)
            stack.append(c)
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(found)


class TorchProfile:
    """torch.profiler over the profiled span, with record_function ranges around major CoTracker3 modules."""

    LABELS = (
        ("fnet", "fnet"),
        ("corr_mlp", "corr_mlp"),
        ("updateformer", "updateformer"),
        ("updateformer.time_blocks", "time_blocks"),
        ("updateformer.space_virtual2point_blocks", "space_v2p"),
        ("updateformer.space_virtual_blocks", "space_virtual"),
        ("updateformer.space_point2virtual_blocks", "space_p2v"),
    )

    def __init__(self, out, raw_model):
        self.out = out
        self.raw_model = raw_model
        self.prof = None
        self.handles = []

    @staticmethod
    def _unwrap(mod):
        while True:
            inner = getattr(mod, "_orig_mod", None) or getattr(mod, "module", None)
            if inner is None or inner is mod:
                return mod
            mod = inner

    @staticmethod
    def _find(root, dotted):
        obj = TorchProfile._unwrap(root)
        for part in dotted.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
            obj = TorchProfile._unwrap(obj)
        return obj

    def start(self):
        if self.raw_model is not None:
            self._wrap(self._unwrap(self.raw_model), "CoTrackerThreeOffline")
            for dotted, label in self.LABELS:
                mod = self._find(self.raw_model, dotted)
                if isinstance(mod, torch.nn.Module):
                    self._wrap(mod, label)
        from torch.profiler import ProfilerActivity, profile

        self.prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
            profile_memory=False,
        )
        self.prof.__enter__()

    def _wrap(self, mod, label):
        ctx = {}

        def pre(_m, _a):
            r = torch.autograd.profiler.record_function(f"## {label}")
            r.__enter__()
            ctx.setdefault("stack", []).append(r)

        def post(_m, _a, _o):
            if ctx.get("stack"):
                ctx["stack"].pop().__exit__(None, None, None)

        self.handles.append(mod.register_forward_pre_hook(pre))
        self.handles.append(mod.register_forward_hook(post))

    def stop(self, span_s, iterations):
        self.prof.__exit__(None, None, None)
        for h in self.handles:
            h.remove()
        rank = int(os.environ.get("RANK", "0"))
        if rank != 0:
            return
        kernels, annotations, intervals, ops = {}, {}, [], {}
        for e in self.prof.events():
            dev = str(getattr(e, "device_type", ""))
            if e.name.startswith("## "):
                a = annotations.setdefault(e.name[3:], [0.0, 0, 0.0])
                a[0] += getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))
                a[1] += 1
                a[2] += e.cpu_time_total
            elif dev.endswith("CUDA") and not e.name.startswith("Optimizer.step"):
                k = kernels.setdefault(e.name, [0.0, 0])
                k[0] += e.time_range.elapsed_us()
                k[1] += 1
                intervals.append((e.time_range.start, e.time_range.end))
            elif e.name.startswith("aten::") or e.name.startswith("c10d::") or e.name.startswith("nccl"):
                o = ops.setdefault(e.name, [0.0, 0])
                o[0] += e.self_cpu_time_total
                o[1] += 1
        intervals.sort()
        busy, cur = 0.0, None
        for s, t in intervals:
            if cur is None or s > cur[1]:
                if cur:
                    busy += cur[1] - cur[0]
                cur = [s, t]
            else:
                cur[1] = max(cur[1], t)
        if cur:
            busy += cur[1] - cur[0]
        total_kernel = sum(v[0] for v in kernels.values())
        summary = {
            "span_s": span_s,
            "iterations": iterations,
            "gpu_busy_s": busy / 1e6,
            "gpu_busy_fraction": (busy / 1e6) / span_s if span_s else None,
            "kernel_time_s": total_kernel / 1e6,
            "kernels": [
                {
                    "name": n[:300],
                    "total_ms": round(v[0] / 1000, 3),
                    "calls": v[1],
                    "share_of_kernel_time": round(v[0] / total_kernel, 4) if total_kernel else None,
                }
                for n, v in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:80]
            ],
            "annotations": {
                n: {"cuda_ms": round(v[0] / 1000, 2), "calls": v[1], "cpu_ms": round(v[2] / 1000, 2)}
                for n, v in sorted(annotations.items())
            },
            "cpu_ops_self_time": [
                {"name": n, "self_cpu_ms": round(v[0] / 1000, 2), "calls": v[1]}
                for n, v in sorted(ops.items(), key=lambda kv: -kv[1][0])[:40]
            ],
        }
        Path(f"{self.out}.torchprof.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        self.prof.export_chrome_trace(f"{self.out}.trace.json")


class IterTimer:
    """Delimit CoTracker3 steps on optimizer.step()."""

    def __init__(self, warmup, window, repeats, profile=None, profile_iters=5, out=None, raw_model=None):
        self.warmup = warmup
        self.window = window
        self.repeats = repeats
        self.profile = profile
        self.marks = {warmup + k * window - 1: k for k in range(repeats + 1)}
        self.last = max(self.marks)
        if profile:
            self.marks = {warmup - 1: 0}
            self.last = warmup - 1 + profile_iters
        self.profile_iters = profile_iters
        self.it = -1
        self.opt_steps = 0
        self.edges = {}
        self.first_iter_s = None
        self.nvtx_open = False
        self.ends = []
        self.rng = []
        self.torchprof = TorchProfile(out, raw_model) if profile == "torch" else None
        self.profile_t0 = None

    def _open(self):
        torch.cuda.nvtx.range_push(f"iter {self.it + 1}")
        self.nvtx_open = True

    def __call__(self, _opt, _args, _kwargs):
        self.opt_steps += 1
        self.it += 1
        self.ends.append(time.perf_counter())
        self.rng.append(rng_fingerprint())
        if self.nvtx_open:
            torch.cuda.nvtx.range_pop()
            self.nvtx_open = False
        if self.it == 0:
            torch.cuda.synchronize()
            self.first_iter_s = time.perf_counter() - T_START
        if self.profile:
            if self.it == self.warmup - 1:
                torch.cuda.synchronize()
                self.profile_t0 = time.perf_counter()
                self.edges[0] = (self.profile_t0, time.time(), compile_count())
                if self.profile == "nsys":
                    torch.cuda.cudart().cudaProfilerStart()
                else:
                    self.torchprof.start()
            elif self.it == self.last:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                self.edges[1] = (t1, time.time(), compile_count())
                if self.profile == "nsys":
                    torch.cuda.cudart().cudaProfilerStop()
                else:
                    self.torchprof.stop(t1 - self.profile_t0, self.profile_iters)
                raise StopTiming()
            self._open()
            return
        k = self.marks.get(self.it)
        if k is not None:
            torch.cuda.synchronize()
            self.edges[k] = (time.perf_counter(), time.time(), compile_count())
            if self.it == self.last:
                raise StopTiming()
        self._open()

    def report(self):
        windows = []
        n = 1 if self.profile else self.repeats
        size = self.profile_iters if self.profile else self.window
        for k in range(n):
            if k not in self.edges or k + 1 not in self.edges:
                continue
            a, b = self.edges[k], self.edges[k + 1]
            windows.append(
                {
                    "k": k,
                    "iterations": size,
                    "seconds": b[0] - a[0],
                    "wall_start": a[1],
                    "wall_end": b[1],
                    "compiles_in_window": b[2] - a[2],
                }
            )
        return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True, help="output prefix; writes <prefix>.r<rank>.json")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=("nsys", "torch"))
    parser.add_argument("--profile-iters", type=int, default=5)
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    tree = Path(args.tree).resolve()
    os.chdir(tree)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)

    tok, _, _, ut_mod = recipe.import_tree_training(tree)
    train_args = recipe.build_train_args()
    raw_model = recipe.build_model(tree, train_args).cuda()
    raw_model.train()
    model = recipe.BF16AutocastModule(raw_model)

    optimizer, scheduler = tok.fetch_optimizer(train_args, raw_model)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    # Preload sorted Kubric sequences into pinned CPU memory BEFORE warmup/timing
    samples = recipe.load_kubric_samples(
        tree, args.data_root, seed=args.seed, split="train", pin_memory=True
    )

    # Reset RNG streams cleanly right before step 0 so preloading never perturbs training RNG
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)

    timer = IterTimer(
        args.warmup,
        args.window,
        args.repeats,
        args.profile,
        args.profile_iters,
        args.out,
        raw_model=raw_model,
    )
    handle = register_optimizer_step_post_hook(timer)

    status, error = "incomplete", None
    total_target = args.warmup + (args.profile_iters if args.profile else args.window * args.repeats) + 5
    try:
        for step_idx in range(total_target):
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
    except StopTiming:
        status = "ok"
    except BaseException as exc:
        import traceback

        traceback.print_exc()
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        handle.remove()

    result = {
        "status": status,
        "error": error,
        "rank": rank,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "warmup": args.warmup,
        "window": args.window,
        "repeats": args.repeats,
        "profile": args.profile,
        "iterations_seen": timer.it + 1,
        "optimizer_steps": timer.opt_steps,
        "startup_to_first_iteration_s": timer.first_iter_s,
        "windows": timer.report(),
        "iteration_end_s": timer.ends,
        "rng_fingerprints": timer.rng,
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "math_flags_at_end": {
            "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        },
    }
    Path(f"{args.out}.r{rank}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    kill_descendants()
    os._exit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
