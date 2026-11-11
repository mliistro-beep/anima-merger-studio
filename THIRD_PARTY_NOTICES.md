# Third-party notices

Anima Merger Studio is licensed under GPL-3.0-or-later (see `LICENSE`). This file lists the work
of others that the code follows or reuses.

## kohya-ss/sd-scripts

- Project: https://github.com/kohya-ss/sd-scripts
- License: Apache License 2.0
- File: `networks/resize_lora.py`, commit `690ea7f96c23182352ec63def76d431c6120bd2f`
- Used in: `src/anima_merger/core/lora_rank_rules.py`
- What: the formulas of the dynamic rank rules `sv_ratio`, `sv_cumulative` and `sv_fro`, the cap
  at the requested rank and rank 1 for a module with no update (largest singular value at or
  under 1e-6). The formulas are re-implemented, not copied; no source file of sd-scripts is
  included.

## Kneedle

- Paper: V. Satopaa, J. Albrecht, D. Irwin, B. Raghavan, "Finding a 'Kneedle' in a Haystack:
  Detecting Knee Points in System Behavior", 31st International Conference on Distributed
  Computing Systems Workshops (ICDCSW), 2011.
- Used in: `src/anima_merger/core/lora_rank_rules.py` (rule `sv_knee`)
- What: the knee of a curve as the point farthest from the diagonal, applied here to the
  cumulative energy of the singular values of each module. The name `sv_knee` comes from
  ComfyUI-KJNodes, whose formula is not used.
