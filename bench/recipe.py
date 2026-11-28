"""Frozen CoTracker3 Offline Kubric training recipe (facebookresearch/co-tracker @ 82e02e8).

Matches `launch_training_kubric_offline.sh` + `train_on_kubric.py`:
  - Model: CoTrackerThreeOffline(
      stride=4, corr_radius=3, corr_levels=4, window_len=60,
      num_virtual_tracks=64, model_resolution=(384, 512),
      linear_layer_for_vis_conf=True,
    )
  - Precision: torch.amp.autocast("cuda", dtype=torch.bfloat16) around model.forward(),
    FP32 losses (sequence_loss visible * 0.05 + sequence_loss invisible * 0.01 +
    sequence_prob_loss + sequence_BCE_loss), GradScaler(enabled=False),
    clip_grad_norm_(model.parameters(), 1.0).
  - Optimizer & scheduler: AdamW(lr=5e-4, weight_decay=5e-4, eps=1e-8) +
    OneCycleLR(max_lr=5e-4, total_steps=200100, pct_start=0.05,
    cycle_momentum=False, anneal_strategy="cos").
  - Inputs: B=1, T=60, H=384, W=512, N=512, S=60, iters=4 via KubricMovifDataset
    with sorted seq_name order, preloaded deterministically into CPU/pinned memory
    before warmup/timing so disk I/O is excluded from measurements.
"""
import importlib
import importlib.machinery
import importlib.util
import random
import sys
import types
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

ENTRY_TRAIN = "train_on_kubric.py"

UPSTREAM_DEFAULTS = {
    "model_name": "cotracker_three",
    "offline_model": True,
    "batch_size": 1,
    "sequence_len": 60,
    "sliding_window_len": 60,
    "traj_per_sample": 512,
    "model_stride": 4,
    "corr_radius": 3,
    "corr_levels": 4,
    "num_virtual_tracks": 64,
    "crop_size": (384, 512),
    "linear_layer_for_vis_conf": True,
    "train_iters": 4,
    "num_steps": 200000,  # fetch_optimizer uses args.num_steps + 100 -> 200100
    "lr": 5e-4,
    "wdecay": 5e-4,
    "eps": 1e-8,
    "mixed_precision": True,
    "query_sampling_method": "random",
    "add_huber_loss": True,
    "train_only_on_visible": False,
    "sample_vis_last_frame": True,
    "use_augs": False,
    "random_seq_len": False,
    "random_frame_rate": False,
    "random_number_traj": False,
}


def build_train_args(
    *,
    num_steps: int = UPSTREAM_DEFAULTS["num_steps"],
    lr_scale: float = 1.0,
) -> types.SimpleNamespace:
    """Build namespace matching train_on_kubric.py argparse attributes for frozen recipe."""
    return types.SimpleNamespace(
        model_name=UPSTREAM_DEFAULTS["model_name"],
        offline_model=UPSTREAM_DEFAULTS["offline_model"],
        batch_size=UPSTREAM_DEFAULTS["batch_size"],
        sequence_len=UPSTREAM_DEFAULTS["sequence_len"],
        sliding_window_len=UPSTREAM_DEFAULTS["sliding_window_len"],
        traj_per_sample=UPSTREAM_DEFAULTS["traj_per_sample"],
        model_stride=UPSTREAM_DEFAULTS["model_stride"],
        corr_radius=UPSTREAM_DEFAULTS["corr_radius"],
        corr_levels=UPSTREAM_DEFAULTS["corr_levels"],
        num_virtual_tracks=UPSTREAM_DEFAULTS["num_virtual_tracks"],
        crop_size=tuple(UPSTREAM_DEFAULTS["crop_size"]),
        linear_layer_for_vis_conf=UPSTREAM_DEFAULTS["linear_layer_for_vis_conf"],
        train_iters=UPSTREAM_DEFAULTS["train_iters"],
        num_steps=int(num_steps),
        lr=UPSTREAM_DEFAULTS["lr"] * float(lr_scale),
        wdecay=UPSTREAM_DEFAULTS["wdecay"],
        mixed_precision=UPSTREAM_DEFAULTS["mixed_precision"],
        query_sampling_method=UPSTREAM_DEFAULTS["query_sampling_method"],
        add_huber_loss=UPSTREAM_DEFAULTS["add_huber_loss"],
        train_only_on_visible=UPSTREAM_DEFAULTS["train_only_on_visible"],
        random_seq_len=UPSTREAM_DEFAULTS["random_seq_len"],
        random_frame_rate=UPSTREAM_DEFAULTS["random_frame_rate"],
        random_number_traj=UPSTREAM_DEFAULTS["random_number_traj"],
    )


def _ensure_stub_module(name: str, attrs: dict):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    mod._bench_stub = True
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def install_training_stubs():
    """Inject tiny stubs ONLY for absent optional logger/launcher packages needed to import train_on_kubric.py."""
    if importlib.util.find_spec("pytorch_lightning") is None:
        class _DummyLightningLite:
            def __init__(self, *args, **kwargs):
                pass

        class _DummyDDPStrategy:
            def __init__(self, *args, **kwargs):
                pass

        pl_lite = _ensure_stub_module("pytorch_lightning.lite", {"LightningLite": _DummyLightningLite})
        pl_strat = _ensure_stub_module("pytorch_lightning.strategies", {"DDPStrategy": _DummyDDPStrategy})
        _ensure_stub_module("pytorch_lightning", {"lite": pl_lite, "strategies": pl_strat})

    if importlib.util.find_spec("tensorboard") is None:
        class _DummySummaryWriter:
            def __init__(self, *args, **kwargs):
                pass

            def add_scalar(self, *args, **kwargs):
                pass

            def add_scalars(self, *args, **kwargs):
                pass

            def close(self):
                pass

        _ensure_stub_module("tensorboard", {})
        _ensure_stub_module("torch.utils.tensorboard", {"SummaryWriter": _DummySummaryWriter})

    if importlib.util.find_spec("matplotlib") is None:
        class _DummyColorMap:
            def __call__(self, *args, **kwargs):
                return (0.0, 0.0, 0.0, 1.0)

        class _DummyCm:
            @staticmethod
            def get_cmap(*args, **kwargs):
                return _DummyColorMap()

        plt_mod = _ensure_stub_module("matplotlib.pyplot", {})
        cm_mod = _ensure_stub_module("matplotlib.cm", {"get_cmap": _DummyCm.get_cmap})
        _ensure_stub_module("matplotlib", {"cm": _DummyCm, "pyplot": plt_mod})
        sys.modules["matplotlib.cm"] = cm_mod

    if importlib.util.find_spec("mediapy") is None:
        _ensure_stub_module("mediapy", {})


def clear_tree_modules():
    """Remove cached CoTracker modules so the next import loads cleanly from the target tree."""
    for mod_name in list(sys.modules):
        if mod_name == "train_on_kubric" or mod_name == "cotracker" or mod_name.startswith("cotracker."):
            sys.modules.pop(mod_name, None)


def import_tree_training(tree: Path):
    """Import train_on_kubric and CoTrackerThreeOffline cleanly from `<tree>`."""
    tree = Path(tree).resolve()
    install_training_stubs()
    clear_tree_modules()
    if str(tree) in sys.path:
        sys.path.remove(str(tree))
    sys.path.insert(0, str(tree))

    tok = importlib.import_module("train_on_kubric")
    if Path(tok.__file__).resolve() != (tree / ENTRY_TRAIN).resolve():
        raise RuntimeError(f"train_on_kubric imported from {tok.__file__}, expected {tree / ENTRY_TRAIN}")
    ct_mod = importlib.import_module("cotracker.models.core.cotracker.cotracker3_offline")
    ds_mod = importlib.import_module("cotracker.datasets.kubric_movif_dataset")
    ut_mod = importlib.import_module("cotracker.datasets.utils")
    return tok, ct_mod.CoTrackerThreeOffline, ds_mod.KubricMovifDataset, ut_mod


def build_model(tree: Path, args: Optional[types.SimpleNamespace] = None):
    """Construct CoTrackerThreeOffline from `<tree>` with exact frozen hyperparameters."""
    if args is None:
        args = build_train_args()
    _, CoTrackerThreeOffline, _, _ = import_tree_training(tree)
    return CoTrackerThreeOffline(
        stride=args.model_stride,
        corr_radius=args.corr_radius,
        corr_levels=args.corr_levels,
        window_len=args.sliding_window_len,
        num_virtual_tracks=args.num_virtual_tracks,
        model_resolution=tuple(args.crop_size),
        linear_layer_for_vis_conf=args.linear_layer_for_vis_conf,
    )


def _cast_float_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() and obj.dtype != torch.float32 else obj
    if isinstance(obj, list):
        return [_cast_float_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_float_tree(x) for x in obj)
    return obj


class BF16AutocastModule:
    """Thin LightningLite-equivalent bf16 autocast wrapper around CoTrackerThreeOffline.forward()."""

    def __init__(self, module: torch.nn.Module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        # Upstream train_on_kubric.py creates `queries` on CPU (`torch.empty((B, N, D))`).
        # Move `queries` to `video.device` when needed so unmodified upstream code runs on CUDA;
        # zero-cost no-op if `queries` is already on `video.device`.
        video = kwargs.get("video", args[0] if len(args) > 0 else None)
        if isinstance(video, torch.Tensor):
            if "queries" in kwargs and isinstance(kwargs["queries"], torch.Tensor):
                if kwargs["queries"].device != video.device:
                    kwargs = dict(kwargs, queries=kwargs["queries"].to(video.device))
            elif len(args) > 1 and isinstance(args[1], torch.Tensor):
                if args[1].device != video.device:
                    args = (args[0], args[1].to(video.device), *args[2:])

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.module(*args, **kwargs)

        # Upcast predictions outside autocast so downstream sequence_loss / BCE / prob losses run in FP32.
        if isinstance(out, tuple) and len(out) == 4:
            tracks, visibility, confidence, train_data = out
            return (
                _cast_float_tree(tracks),
                _cast_float_tree(visibility),
                _cast_float_tree(confidence),
                _cast_float_tree(train_data),
            )
        return _cast_float_tree(out)

    def __getattr__(self, name: str):
        return getattr(self.module, name)


def load_kubric_samples(
    tree: Path,
    data_root: str,
    *,
    seed: int = 42,
    split: str = "train",
    pin_memory: bool = False,
) -> List[object]:
    """Load and deterministically preload sorted Kubric sequences into CPU/pinned memory."""
    _, _, KubricMovifDataset, ut_mod = import_tree_training(tree)
    ds = KubricMovifDataset(
        data_root=str(Path(data_root).resolve()),
        crop_size=UPSTREAM_DEFAULTS["crop_size"],
        seq_len=UPSTREAM_DEFAULTS["sequence_len"],
        traj_per_sample=UPSTREAM_DEFAULTS["traj_per_sample"],
        sample_vis_last_frame=UPSTREAM_DEFAULTS["sample_vis_last_frame"],
        use_augs=UPSTREAM_DEFAULTS["use_augs"],
        random_seq_len=UPSTREAM_DEFAULTS["random_seq_len"],
        random_frame_rate=UPSTREAM_DEFAULTS["random_frame_rate"],
        random_number_traj=UPSTREAM_DEFAULTS["random_number_traj"],
        split=split,
    )
    ds.seq_names = sorted(ds.seq_names)
    if not ds.seq_names:
        raise RuntimeError(f"no Kubric sequences found in {data_root}")

    # Re-seed after KubricMovifDataset.__init__ (which resets np/torch seeds to 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    samples = []
    use_pin = bool(pin_memory and torch.cuda.is_available())
    for i in range(len(ds)):
        sample, gotit = ds[i]
        batch, gotit_list = ut_mod.collate_fn_train([(sample, gotit)])
        if not all(gotit_list):
            raise RuntimeError(f"Kubric sample {ds.seq_names[i]} failed trajectory sampling (gotit={gotit_list})")
        if use_pin:
            batch.video = batch.video.pin_memory()
            batch.trajectory = batch.trajectory.pin_memory()
            batch.visibility = batch.visibility.pin_memory()
            if batch.valid is not None:
                batch.valid = batch.valid.pin_memory()
        samples.append(batch)
    return samples


def batch_to_cuda(batch, ut_mod=None):
    """Create a fresh CUDA float32 CoTrackerData copy without mutating the preloaded CPU/pinned cache."""
    if ut_mod is not None:
        CoTrackerData = ut_mod.CoTrackerData
    else:
        CoTrackerData = type(batch)
    return CoTrackerData(
        video=batch.video.float().cuda(non_blocking=batch.video.is_pinned()),
        trajectory=batch.trajectory.float().cuda(non_blocking=batch.trajectory.is_pinned()),
        visibility=batch.visibility.float().cuda(non_blocking=batch.visibility.is_pinned()),
        valid=batch.valid.float().cuda(non_blocking=batch.valid.is_pinned()) if batch.valid is not None else None,
        seq_name=list(batch.seq_name) if isinstance(batch.seq_name, list) else batch.seq_name,
    )
