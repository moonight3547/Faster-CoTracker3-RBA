# Faster-CoTracker3

An independent audit on a fresh A100 workspace measured **3.0799×** (869.6 → 282.3 ms/step). Both fresh 2% LR controls crossed the frozen threshold. The enabled candidate also failed the intentional visibility/confidence loss-omission test, as required. [Independent A100 review](results/review/REPORT.md).

CoTracker3 Offline point-tracking training on one A100-SXM4-80GB. The selected R38 implementation achieved **3.0742x** in the original external check and **3.0937x** in a second external check of the same configuration. The measured training step went from 885.7 ms to 288.1 ms in the first check. This applies to the frozen Kubric recipe with B=1, 60 frames, 512 tracks, 384x512 input and four refinement iterations. The mean tracking error and visibility metrics come from four held-out sequences after 16 training updates.

## Reproduce

```sh
git clone https://github.com/moonight3547/Faster-CoTracker3-RBA.git /root/gpufree-data/Faster-CoTracker3
cd /root/gpufree-data/Faster-CoTracker3
```

Use Linux with a CUDA 12.8 toolkit, nvcc, a matching NVIDIA driver and Python 3.11.13. The original freeze fingerprints five project files and the dataset under absolute paths. Use /root/gpufree-data/Faster-CoTracker3 as the checkout location and /root/gpufree-data/cotracker_assets as the assets location, or mount those paths to the equivalent locations on your host. The prepared inputs comprise sixteen training and four validation sequences from Meta's public CoTracker3_Kubric release. The downloaded data remain outside this repository.

```sh
export ASSETS=/root/gpufree-data/cotracker_assets
mkdir -p "$ASSETS" /root/gpufree-data/tmp/cotracker
python3.11 -m venv "$ASSETS/env"
. "$ASSETS/env/bin/activate"
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.2.6 scipy==1.17.1 opencv-python-headless==5.1.0.95 imageio==2.38.2 einops==0.8.1 pillow==11.0.0 hydra-core==1.3.2 tqdm ninja packaging matplotlib omegaconf tensorboard
python -m pip install --no-build-isolation flash-attn==2.7.4.post1
python scripts/prepare_sources.py
python scripts/fetch_public_assets.py
python bench/bench.py time --tree targets/reference --config configs/baseline.json --out runs/baseline
python bench/bench.py check --tree targets/candidate-r38 --config configs/native_encoder.json --out runs/candidate
python bench/bench.py e2e --tree targets/candidate-r38 --config configs/native_encoder.json --out runs/heldout
```

The independent official A-B-A measurement uses the pinned RBA framework's goal/clawo/judge.sh and accept.py. The benchmark keeps the CoTracker flags off for its baseline. Initial weights are seeded by the training recipe. See GOAL.md and results for the original frozen configuration, six reference seeds, normal-candidate test, learning-rate control and strict upstream checkpoint reload. The kernel timing covers the complete training step on preloaded examples. Training throughput and held-out quality are separate measurements.

The patch modifies facebookresearch/co-tracker at commit 82e02e8029753ad4ef13cf06be7f4fc5facdda4d. Its original attribution and CC BY-NC 4.0 license are included as UPSTREAM-LICENSE.md. The numerical comparison module is reconstructed from DAGroup-PKU/ResearchBoost-Agent at 9d1301de6995f0b54d2783f566ac8e014db1ccc7.

## External final replay

With the environment above active, run `python scripts/replay_final.py` on a dedicated Linux A100. It checks every entry in the original launch digest, checks out the original RBA revision, and invokes its external clawo judge and acceptance programs in direct mode. The resulting JSON is written under runs/clawo-final. Replays need one idle GPU and must run sequentially in a checkout.

## Reproduce the learning-rate control

With the same R38 flags used for timing, record the frozen seed with its learning rate raised by 2%, then compare the observed endpoints to the original 3σ reference.

```sh
python bench/bench.py record --tree targets/candidate-r38 --config configs/native_encoder.json --out runs/r38-lr102 --traj-seeds 42 --variant lr_control
python -m numerics traj-compare --frozen bench/traj/frozen.json --cand runs/r38-lr102 --sigma-k 3 --out runs/r38-lr102-verdict.json
```

The new independent observations are recorded in [the review](results/review/REPORT.md). The evaluation uses randomly initialized, seed-controlled training weights and saves its own checkpoint.
