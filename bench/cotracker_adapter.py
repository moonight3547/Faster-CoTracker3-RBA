"""numerics adapter for CoTracker3 Offline training (facebookresearch/co-tracker @ 82e02e8, train_on_kubric.py).

build() reproduces the exact CoTracker3 Offline training setup on sorted, preloaded Kubric sequences:
  - installs lightweight training stubs only if optional packages (pytorch_lightning, tensorboard, matplotlib) are absent;
  - constructs CoTrackerThreeOffline(stride=4, corr_radius=3, corr_levels=4, window_len=60,
      num_virtual_tracks=64, model_resolution=(384, 512), linear_layer_for_vis_conf=True);
  - creates AdamW(lr=5e-4, weight_decay=5e-4, eps=1e-8) + OneCycleLR(max_lr=5e-4, total_steps=200100,
      pct_start=0.05, cycle_momentum=False, anneal_strategy="cos") via tree/train_on_kubric.py::fetch_optimizer;
  - preloads sorted Kubric sequences into CPU memory with deterministic seeding before step 0.

step() executes one full training iteration:
  optimizer.zero_grad(set_to_none=True) -> train_on_kubric.forward_batch(batch, bf16_model, args)
  -> loss.backward() -> clip_grad_norm_(1.0) -> optimizer.step() -> scheduler.step().

invariants() strictly checks step count, optimizer step count, batch_digest, queries validity
(all queried (t, x, y) finite, 0 <= t < T, and visible in ground-truth visibility), and learning rate.
"""
import gc
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from numerics.adapter import Adapter, Objects
from bench import recipe

WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_checkpoint_wrapped_module.")


def strip(name: str) -> str:
    for p in WRAPPER_PREFIXES:
        name = name.replace(p, "")
    return name


def _digest_batch(batch) -> str:
    h = hashlib.sha256()
    for name in ("video", "trajectory", "visibility", "valid"):
        v = getattr(batch, name, None)
        if isinstance(v, torch.Tensor):
            h.update(name.encode())
            h.update(str(v.dtype).encode() + str(tuple(v.shape)).encode())
            h.update(v.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    seq_name = getattr(batch, "seq_name", None)
    if seq_name is not None:
        h.update(repr(seq_name).encode())
    return h.hexdigest()[:16]


def _unwrap_model(mod: nn.Module) -> nn.Module:
    while True:
        inner = getattr(mod, "_orig_mod", None) or getattr(mod, "module", None)
        if inner is None or inner is mod:
            return mod
        mod = inner


def _validate_queries(queries: torch.Tensor, vis_g: torch.Tensor) -> bool:
    """Verify queried (t, x, y) are finite, in-bounds, and visible in vis_g."""
    if not isinstance(queries, torch.Tensor) or queries.ndim != 3 or queries.shape[-1] < 3:
        return False
    B, T, N = vis_g.shape
    if queries.shape[0] != B or queries.shape[1] != N:
        return False
    if not torch.isfinite(queries).all():
        return False
    t_idx = queries[..., 0].long()
    if (t_idx < 0).any() or (t_idx >= T).any():
        return False
    b_idx = torch.arange(B, device=vis_g.device)[:, None]
    n_idx = torch.arange(N, device=vis_g.device)[None, :]
    t_dev = t_idx.to(vis_g.device)
    sampled_vis = vis_g[b_idx, t_dev, n_idx]
    return bool((sampled_vis > 0).all().item())


class CoTrackerAdapter(Adapter):
    name = "cotracker3_kubric"

    def __init__(self, repo, data_root, scratch, variant=None):
        self.repo = Path(repo).resolve()
        self.data_root = str(data_root)
        self.scratch = Path(scratch)
        if variant not in (None, "lr_control", "nondeterministic"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.case = {}
        self._tok = None
        self._ut_mod = None
        self.train_args = None
        self.raw_model = None
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self._samples = None
        self._opt_steps = 0
        self._opt_hook = None
        self._step_count = 0
        self._last_digest = None
        self._queries_valid = False
        self._tracked_params = {}
        self._prev_params = {}
        self._rank = 0
        self._world_size = 1

    def configure(self, case):
        self.case = dict(case)

    def _apply_determinism(self, det: bool):
        if det and self.variant != "nondeterministic":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            strict = bool(self.case.get("strict_deterministic", False))
            torch.use_deterministic_algorithms(True, warn_only=not strict)
        elif self.variant == "nondeterministic":
            torch.use_deterministic_algorithms(False)
            torch.backends.cudnn.deterministic = False

    def build(self, seed, golden=False):
        if golden:
            raise SystemExit("CoTracker3 Offline (~bf16 autocast + grid_sample); no fp64 golden record")
        det = torch.are_deterministic_algorithms_enabled()
        self._apply_determinism(det)
        self._release()

        os.chdir(self.repo)
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            self._rank = dist.get_rank()
            self._world_size = dist.get_world_size()
        else:
            self._rank = int(os.environ.get("RANK", "0"))
            self._world_size = int(os.environ.get("WORLD_SIZE", "1"))

        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)

        lr_scale = float(self.case.get("lr_scale", 1.0))
        if self.variant == "lr_control":
            lr_scale *= 1.02

        random.seed(int(seed) + self._rank)
        np.random.seed(int(seed) + self._rank)
        torch.manual_seed(int(seed) + self._rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(int(seed) + self._rank)

        tok, _, _, ut_mod = recipe.import_tree_training(self.repo)
        self._tok = tok
        self._ut_mod = ut_mod
        self.train_args = recipe.build_train_args(lr_scale=lr_scale)

        self.raw_model = recipe.build_model(self.repo, self.train_args).cuda()
        self.raw_model.train()
        self.model = recipe.BF16AutocastModule(self.raw_model)

        self.optimizer, self.scheduler = tok.fetch_optimizer(self.train_args, self.raw_model)
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)

        self._opt_steps = 0
        self._step_count = 0

        def _on_step(_opt, _args, _kwargs):
            self._opt_steps += 1

        self._opt_hook = self.optimizer.register_step_post_hook(_on_step)

        self._samples = recipe.load_kubric_samples(
            self.repo, self.data_root, seed=int(seed), split="train", pin_memory=False
        )

        # Reset RNGs after preloading so dataset construction never shifts step-0 training RNG
        random.seed(int(seed) + self._rank)
        np.random.seed(int(seed) + self._rank)
        torch.manual_seed(int(seed) + self._rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(int(seed) + self._rank)

        self._apply_determinism(det)

        raw = _unwrap_model(self.raw_model)
        self._tracked_params = {}
        self._prev_params = {}
        for group_name, mod in (("fnet", raw.fnet), ("updateformer", raw.updateformer)):
            params = [p for p in mod.parameters() if p.requires_grad]
            self._tracked_params[group_name] = params
            self._prev_params[group_name] = [p.detach().clone() for p in params]

    def _release(self):
        if self._opt_hook is not None:
            self._opt_hook.remove()
            self._opt_hook = None
        self._samples = None
        self.model = None
        self.raw_model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self._tracked_params = {}
        self._prev_params = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def objects(self):
        raw = _unwrap_model(self.raw_model)
        return Objects(
            models={"cotracker": raw},
            optimizers={"adamw": self.optimizer},
            ema={},
            sync={"cotracker": "replicated"},
            capture_outputs=(),
            count_forwards=False,
        )

    def phases(self):
        return ["train"]

    def set_phase(self, phase, step):
        if phase != "train":
            raise RuntimeError(f"unexpected phase {phase!r} for CoTracker3")

    def batch(self, step, rank):
        return self._samples[step % len(self._samples)]

    def step(self, step, batch):
        self._last_digest = _digest_batch(batch)
        cuda_batch = recipe.batch_to_cuda(batch, ut_mod=self._ut_mod)
        opt_before = self._opt_steps

        self.optimizer.zero_grad(set_to_none=True)
        output = self._tok.forward_batch(cuda_batch, self.model, self.train_args)
        self._queries_valid = _validate_queries(output["flow"]["queries"], cuda_batch.visibility)

        total_loss = 0
        for v in output.values():
            if "loss" in v:
                total_loss = total_loss + v["loss"]

        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), 1.0)
        self.scaler.step(self.optimizer)
        self.scheduler.step()
        self.scaler.update()

        self._step_count += 1
        if self._opt_steps != opt_before + 1:
            raise RuntimeError(f"expected 1 optimizer step, got +{self._opt_steps - opt_before}")

        losses = {
            "total_loss": total_loss.detach().double(),
            "coord_vis_loss": output["flow"]["loss"].detach().double(),
            "coord_invis_loss": output["flow_invisible"]["loss"].detach().double(),
            "vis_loss": output["visibility"]["loss"].detach().double(),
            "conf_loss": output["confidence"]["loss"].detach().double(),
        }

        with torch.no_grad():
            for group_name, params in self._tracked_params.items():
                prevs = self._prev_params[group_name]
                top_vals = []
                for i, (p, p_prev) in enumerate(zip(params, prevs)):
                    d = (p.detach() - p_prev).abs()
                    prevs[i].copy_(p.detach())
                    if d.numel() > 0:
                        k = max(1, min(d.numel(), int(0.01 * d.numel())))
                        top_vals.append(torch.topk(d.reshape(-1), k, sorted=False).values.mean().double())
                if top_vals:
                    losses[f"step_delta_top1/{group_name}"] = torch.stack(top_vals).mean()

        return losses

    def invariants(self):
        return {
            "step": int(self._step_count),
            "opt_steps": int(self._opt_steps),
            "batch_digest": self._last_digest,
            "queries_valid": bool(self._queries_valid),
            "lr": round(float(self.optimizer.param_groups[0]["lr"]), 12),
        }

    def canonical(self, kind, name, tensor):
        return {strip(name): tensor}

    def save_state(self, path):
        raise NotImplementedError("CoTracker3 cases start from deterministic seeded initialization")

    def load_state(self, path):
        raise NotImplementedError("CoTracker3 cases start from deterministic seeded initialization")
