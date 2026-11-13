"""Thresholds of the epoch comparison: when a growth or a movement is worth saying.

The measures of the comparison are certain (they are computed on the weights). These numbers are
NOT: they come from synthetic tests and a first reading of real epochs, and what they mean for the
images is to verify on Anima. They are to be calibrated in M3 with generated previews. They are
here, in one place, so the calibration changes one file.
"""

from typing import Final

# Signal a, growth without a new direction: the norm grows by more than this fraction between
# two consecutive epochs per 1000 steps (per epoch when the step counts are not known for every
# epoch or do not increase: an epoch is then taken as about 1000 steps, the usual size of one)
# while the direction stays the same, counting only the steps that start at or after the first
# epoch whose direction is already the final one (`STABLE_DIRECTION_COSINE`): in the first epochs
# a LoRA grows fast in one direction, which is not overcooking.
GROWTH_LIMIT: Final = 0.15
SAME_DIRECTION_COSINE: Final = 0.99

# Signal b, concentrated growth: the share of a block in the total energy rises by this factor
# between the first and the last epoch. The first share counts as at least the smallest share that
# is significant (`core.compat_verdict.is_significant`), so a block that starts from nothing is
# measured against that, never against a near-zero number.
CONCENTRATION_FACTOR: Final = 1.5

# Candidate epochs: the direction of an epoch is the final one (cosine) and the next epoch moves
# the LoRA less than this (relative movement).
STABLE_DIRECTION_COSINE: Final = 0.95
SMALL_MOVEMENT: Final = 0.10

# Candidate "the final epoch at a lower strength": only when that strength is below this. At a
# strength of about 1 (or above) the candidate would say "use the final epoch as it is", which is
# no advice.
FINAL_STRENGTH_BELOW: Final = 0.95

TOP_GROWING_BLOCKS: Final = 3
MAX_CANDIDATES: Final = 3
