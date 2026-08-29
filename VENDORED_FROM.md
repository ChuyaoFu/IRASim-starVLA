# Vendored StarVLA provenance

- Upstream repository: `git@github.com:ChuyaoFu/starVLA.git`
- Upstream branch: `codex/irasim-vlm-world-model`
- Commit: `6de4eeb06eca82a1d851e8a7ae6fb0c5817ec792`
- Commit date: `2026-08-06T14:41:07+08:00`
- Commit subject: `feat(world-model): train final symmetric Qwen ACWM`
- License: MIT; see `LICENSE` in this directory.

The snapshot was copied from the clean Git worktree using its tracked-file
list. The nested `.git` directory, Python bytecode, caches, datasets, models,
and checkpoints are not vendored.

LightEWM adds small portability patches to the primary all-50-task S-VAE and
QwenOFT launchers/config so they derive paths from the enclosing repository
and use the active Python environment. Model architecture and training logic
are unchanged.
