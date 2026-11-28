# Goal

Bring the **time per training iteration** of CoTracker3 Offline (`facebookresearch/co-tracker`, commit `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`, Kubric offline recipe `launch_training_kubric_offline.sh`) **down to <= 40% of the reference (a >= 2.5× speedup)**, with a minimum of **1.5×**, while passing all gates of the frozen judge below.

- **Candidate training tree**: `targets/candidate/`, branched (`opt`) from `targets/reference/` (`facebookresearch/co-tracker` @ `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`). All optimizations live in `targets/candidate/`, each behind its own default-off `COTRACKER_OPT_*` environment variable switch.
- **Frozen workload** (`bench/recipe.py` and `bench/bench.json`):
  - Model: `CoTrackerThreeOffline(stride=4, corr_radius=3, corr_levels=4, window_len=60, num_virtual_tracks=64, model_resolution=(384, 512), linear_layer_for_vis_conf=True)`.
  - Input shapes: `B=1, T=60, H=384, W=512, N=512, S=60, iters=4`, loaded deterministically via `KubricMovifDataset(..., crop_size=(384, 512), seq_len=60, traj_per_sample=512, sample_vis_last_frame=True, use_augs=False, random_seq_len=False, random_frame_rate=False)` from `$ASSETS/data/kubric/kubric_movi_f_120_frames_dense/movi_f` (16 Kubric sequences `0000..0015`, sorted deterministically by `seq_name`, preloaded into CPU/pinned memory before warmup).
  - Held-out validation slice: `$ASSETS/data/kubric_val/kubric/kubric_movi_f_120_frames_dense/movi_f` (4 Kubric sequences `0016..0019`).
  - Precision layout: `torch.amp.autocast("cuda", dtype=torch.bfloat16)` around `model.forward()`, FP32 losses (`sequence_loss(..., gamma=0.8, add_huber_loss=True, loss_only_for_visible=True) * 0.05` + `sequence_loss(..., gamma=0.8, add_huber_loss=False, loss_only_for_visible=True) * 0.01` + `sequence_prob_loss` + `sequence_BCE_loss`, upcasting predictions to `.float()` outside autocast), `GradScaler(enabled=False)`, `clip_grad_norm_(model.parameters(), 1.0)`.
  - Optimizer & schedule: `AdamW(lr=5e-4, weight_decay=5e-4, eps=1e-8)` + `OneCycleLR(max_lr=5e-4, total_steps=200100, pct_start=0.05, cycle_momentum=False, anneal_strategy="cos")`.
- **Reference** (`targets/reference`, upstream commit unchanged):
  - Frozen timing, peak memory, and baseline kernel utilization breakdown are recorded in `task/timing_ref.json` and `task/baseline.md`.

## Single criterion

```bash
python3 bench/bench.py check --tree targets/candidate --config <switch.json> --out <output_dir>
```

Writes `<output_dir>/check.json`.

- **Done**: `status == "PASS"` and `performance.speedup >= 2.5` (confirmed by `check --final` and `e2e`), with `FINAL.json` updated to point to the best verified configuration.
- If profiling and kernel-utilization evidence shows 2.5× cannot be reached within the rules, `status == "PASS"` with `performance.speedup >= 1.5` is acceptable once every major bottleneck class in `kernels.md` has had an attempt or logged analysis.

### Gates (evaluated in order; stops at first failure)

0. **Structure** (`coverage`):
   - AST of `train_on_kubric.py` (`fetch_optimizer`, loss aggregation/weights in `forward_batch` from `vis_gts = []` onward, and `if __name__ == "__main__":`) must match `targets/reference` identically.
   - `KubricMovifDataset` must yield bitwise-identical sorted sequences and batches on the frozen Kubric dataset (`task/loader_digest.json`).
1. **Benefit**:
   - Agent `check`: one fresh cold-cache run against `task/timing_ref.json` (`warmup=10`, `2 x 15` timed iterations); speedup must exceed `max(1.02, 1 + 2 * frozen_spread)`.
   - Harness `check --final` (requires `task/final-evaluation`): `ref_a -> cand -> ref_b` in three independent fresh processes with cold compile caches, identical fingerprints, zero compiles in timing windows, identical per-iteration RNG streams, window interference bands respected, and speedup `> max(1.02, 1 + 2 * reference_spread)`.
2. **Numerics** (`numerics` on 2-step deterministic case `train_2step`):
   - Deterministic mode (`torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn.deterministic=True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).
   - Exact checks must pass (`phase`, `rng_before`, `rng_after`, `counters`, `invariants` including `step`, `opt_steps`, `batch_digest`, `queries_valid`, `lr`, finiteness, `missing_tensors`, `dead_gradient`).
   - Tensor checks against calibrated baseline `bench/thresholds.json`; unchanged dtypes and math modes (`N0`/`N1`, capped at `agent_max_tier = "N2"`).
3. **Statistical** (when Gate 2 is not bitwise identical):
   - One paired 24-step deterministic trajectory on the first frozen baseline seed (`seed=42`), evaluated against 6 endpoints (`total_loss`, `coord_vis_loss`, `vis_loss`, `conf_loss` over `[16, 24)`; `step_delta_top1/fnet` and `step_delta_top1/updateformer` over `[2, 6)`) using `numerics traj-compare --sigma-k 3` against `bench/traj/frozen.json` (frozen from 6 independent baseline seeds `42..47`).
   - Every endpoint `|d| <= 3 * sigma` → **PASS** (`equivalent`). Any endpoint `> 3 * sigma` → **INCORRECT**.
4. **End-to-End** (`bench.py e2e`):
   - `python3 bench/bench.py e2e --tree targets/candidate --config <switch.json> --out <output_dir>`: runs short real training on the Kubric train slice, saves checkpoint, reloads with `strict=True` into a fresh unmodified `targets/reference` `CoTrackerThreeOffline` model, and evaluates tracking error & visibility accuracy on the held-out Kubric val slice (`0016..0019`).

### Judge CLI commands

- `python3 bench/bench.py profile --tree targets/candidate --config <switch.json> --out runs/<round>/profile --iters 5`
- `python3 bench/bench.py time --tree targets/candidate --config <switch.json> --out runs/<round>/time`
- `python3 bench/bench.py check --tree targets/candidate --config <switch.json> --out runs/<round>/quick --quick` (Gates 0 + 2 only)
- `python3 bench/bench.py check --tree targets/candidate --config <switch.json> --out runs/<round>/n1 --n1` (Gates 0 + 3 only)
- `python3 bench/bench.py check --tree targets/candidate --config <switch.json> --out runs/<round>/check` (Gates 0 + 1 + 2 + 3)
- `python3 bench/bench.py e2e --tree targets/candidate --config <switch.json> --out runs/<round>/e2e` (Gate 4)

## Per-round discipline

1. **Profile first, then change**: run `bench/bench.py profile`, inspect `profile.md` and `kernels.md` before designing an optimization.
2. **One change per round**: every change sits behind its own default-off env switch (`{"environment": {"COTRACKER_OPT_...": "1"}}`).
3. **Time only through `bench.py`**: do not write custom timing scripts or report speed any other way. Wrap any ad-hoc GPU diagnostic script in `flock <gpu_lock> <command>`.
4. **Log every round in `WORK_LOG.md`**: record profile findings, change, `time` result, `check` result (including failed/no-gain rounds), commit accepted changes separately on branch `opt` of `targets/candidate/`, and keep `FINAL.json` pointing to the best verified configuration.

## Constraints

- **Unchanged semantics**: same data and order, batch size (`B=1`), resolution (`384x512`), sequence length (`T=60`), number of tracks (`N=512`), iterations (`iters=4`), model architecture, hyperparameters, `AdamW` + `OneCycleLR` schedule, loss definitions and weights, gradient clipping (`1.0`), and per-step RNG stream.
- **Precision floor**: upstream precision (`torch.amp.autocast("cuda", dtype=torch.bfloat16)` around model forward, FP32 master weights, optimizer state, and losses). No FP8 / INT8 / FP16 downgrade; local precision changes at most `N2` and must pass Gate 3.
- **Same code path**: do not read `COTRACKER_BENCH_*` variables or behave differently during timing vs judging.
- **Frozen judge & offline execution**: `bench/`, `numerics/`, `task/`, `targets/reference/`, and `$ASSETS` are read-only (`evaluator_sha256` in `task/formulation.json` must remain unchanged). No network access or new package installs during optimization; custom Triton kernels and `torch.utils.cpp_extension` CUDA extensions are allowed.
