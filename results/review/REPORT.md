# Independent CoTracker3 review

The R38 source and frozen judge were copied to a fresh evaluation workspace. Before GPU work began, 41 RBA launch hashes and 2,425 input fingerprints matched. The external clawo final judge and the independent acceptance program passed with the same evaluator and candidate source digest.

| Run | Reference, ms/step | R38, ms/step | Speedup | A-B-A reference spread |
|---|---:|---:|---:|---:|
| New isolated final | 869.60 | 282.30 | 3.0799× | 0.18% |

Two fresh processes each applied the original 1.02× LR control to the enabled R38 candidate. The `step_delta_top1_fnet` deviations were +3.20915σ and +3.21201σ. The frozen cutoff is 3σ. The recorded verdicts were `different` and `different`. The candidate's ordinary trajectory uses a single paired 24-step seed and six frozen baseline seeds for calibration.

In a disposable copy of the enabled R38 tree, the visibility and confidence objectives were both zeroed. The unchanged frozen judge returned `INCORRECT` on this [semantic negative](semantic-r38/check.json). Reproduce it with `python scripts/review_semantic.py`.

Both implementations then trained for 16 updates. Each freshly written checkpoint strictly reloaded into the upstream evaluation model and ran on all four held-out Kubric sequences.

| Implementation | Mean L2, px | Visibility accuracy | Within 4 px | Within 16 px |
|---|---:|---:|---:|---:|
| Reference | 27.3647 | 0.8954 | 0.4307 | 0.5854 |
| Candidate | 27.3647 | 0.8954 | 0.4308 | 0.5854 |

The original R38 checks reported 3.0742× and 3.0937×. The [later R47 configuration](../phase2/r47-split-tail/aba/check.json) reached 3.1058× on the same source tree. Its [independent LR control](../phase2/r47-split-tail/lr-control.json) stayed inside the frozen band (2.83177σ). The public case selects R38. Timing covers the specified warmed training step. The held-out sample comprises four sequences.

[External final](official.json) · [Independent review summary](audit.json) · [Control 1](lr102-1.json) · [Control 2](lr102-2.json) · [Reference evaluation](e2e-reference/e2e.json) · [R38 evaluation](e2e-candidate/e2e.json)

The A100 runtime used RBA's direct host mode. The integrity evidence comes from the externally recorded launch hashes, the immutable source and input comparisons and the separate verification processes.
