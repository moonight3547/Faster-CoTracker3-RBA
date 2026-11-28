# Phase 1 冻结与独立复验

2026-11-28 在单卡 A100-SXM4-80GB 上完成核验。冻结裁判 SHA-256 为 `22b5b250dff76f34d0ae09e36181e60176bdf6690aed1188c1d7868fcf87445a`。服务器按清单校验了 2,425 个输入，全部匹配。本地恢复两步参考张量和六个种子的轨迹记录后，独立计算得到同一裁判指纹。

三进程冷缓存基线为 0.8736 秒/步，离散度 0.97%，峰值显存 35.46 GiB。[计时原件](../../task/timing_ref.json) · [冻结文件校验清单](frozen-files.sha256.json)

| 语义负例 | 张量违规数 | 轨迹判定 | 顶层判定 |
|---|---:|---|---|
| Antigravity 最终验收汇总 | 1,452 | different | INCORRECT |
| Codex 独立复验 | 1,454 / 1,886 | different，6 个端点中 5 个越界 | INCORRECT |

独立复验在上游树的临时副本中，将 `sequence_BCE_loss` 和 `sequence_prob_loss` 的返回值分别乘以零。使用冻结裁判的 `check --skip-timing` 运行结构、张量和统计检查。该负例预期被拒绝。原始七项验收全部满足预期，其中学习率提高 2% 的反控在 `fnet` 端点达到 3.008σ。

[原验收汇总](../acceptance_summary.json) · [独立复验顶层判定](semantic-check.json) · [张量对照](semantic-numerics.json) · [轨迹端点](semantic-trajectory.json)
