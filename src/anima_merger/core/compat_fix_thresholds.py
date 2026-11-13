"""Thresholds and tolerances of the conflict fix (`core.compat_fix`), in one place.

The measures of the fix (cosine, overlap, strength, energy) are computed on the weights and are
certain. The numbers below are of two kinds, and each says which: a numerical tolerance (certain:
it follows from the precision of the numbers) or a judgement about what matters for the images
(to verify on Anima: it was never calibrated with generated images).
"""

from typing import Final

# The amount of the projection: 0 changes nothing, 1 (the default) removes all the common part.
NO_AMOUNT: Final = 0.0
FULL_AMOUNT: Final = 1.0
# Both LoRAs of the pair are measured and recorded at this strength, with no block weights.
PAIR_STRENGTH: Final = 1.0

# The soft projection of the paper (NP-LoRA, arXiv 2511.11051) with its recommended mu = 0.5 is
# the amount mu / (1 + mu) = 1/3, shown to the user as 0.33. It is NOT the default (the default
# removes the whole common part, amount 1); the help text of the command quotes it. That the
# paper's value is good for Anima is to verify: it was tuned for SDXL with rank-8 LoRAs.
PAPER_SOFT_MU: Final = 0.5
PAPER_SOFT_AMOUNT: Final = PAPER_SOFT_MU / (1.0 + PAPER_SOFT_MU)

# A direction of the reference whose singular value is at most this share of the strongest one of
# its module is not a direction: its energy is below 1e-12 of the module, under the rounding of
# the float32 factors (a unit of rounding is 1.2e-7), so it is noise. Certain (numerical).
NEGLIGIBLE_DIRECTION: Final = 1e-6

# Less than this share of the energy of the LoRA to fix remaining in total (or in a block) means
# that the two LoRAs are mostly the same thing and the projection erases the one to fix. 0.40 is
# a judgement: to verify on Anima.
LOW_REMAINING: Final = 0.40

# After the fix with amount 1 and all directions the cosine of the pair is 0. When the numbers
# written in the output precision (fp16, bf16) make it differ from 0 by more than this, the
# rounding is told to the user. A judgement (a cosine of 0.01 is far below the "red" limits of
# the compatibility check): to verify on Anima.
ROUNDING_COSINE_TOLERANCE: Final = 0.01

# How many blocks a finding lists by number before it says "and N more". Presentation only.
SHOWN_BLOCKS: Final = 12

# The largest rank of a module of either LoRA the fix accepts, in every module where both LoRAs
# have an update (it is corrected or measured there, with a QR and an SVD of both). `MAX_LORA_RANK`
# (4096, in `core.lora_format`) is the sanity bound of a LoRA FILE and is not reused: the fix runs
# a QR and an SVD in float64 on matrices with `rank` columns and as many rows as the module has
# inputs or outputs (several thousand), for every module of the pair, and at a rank of 4096 each is
# a matrix of 100 MB or more and the run takes many minutes. Real LoRAs have a rank of 4 to 256
# (the user's own: 16 to 64), so 1024 refuses only a file that is not a normal LoRA. Certain
# (a limit of cost, not of quality). It is also the most `directions` can ask for: the
# reference cannot have more.
MAX_FIX_RANK: Final = 1024

# The "same initialisation" warning (input side only). In each module the share of the energy of
# the `down` matrix of the LoRA to fix that lies inside the input directions of the reference is
# measured with the factors already in memory (no extra read, a (rank x directions) product), and
# so is the share that unrelated matrices would have by chance (directions / inputs). The
# warning is given when the share is at least SAME_INIT_MIN_SHARE and at least
# SAME_INIT_CHANCE_RATIO times the chance. On the user's real LoRAs, all trained with seed 42, the
# share was 85-88% against a chance of about 3% (ratio about 28), and two epochs of one LoRA gave
# 99%. 0.5 and 5 are judgements well below those measures and well above what unrelated
# initialisations give (the share equals the chance): probable, not calibrated on more files.
SAME_INIT_MIN_SHARE: Final = 0.5
SAME_INIT_CHANCE_RATIO: Final = 5.0

# What was measured on a few real LoRAs, all trained with seed 42 (the user's own), written once so
# that every message quotes the same numbers. With the output side at amount 1 and every direction
# 92-96% of the update of an unrelated LoRA remained, with the input side 33-38%; for two epochs of
# one training the output side kept 3.6%. It is a measure on a few files, not a law: probable, not
# calibrated on more LoRAs, and that the images improve is to verify on Anima. The sentence goes
# after "the output side", so "it" is the output side.
SAME_SEED_OUTPUT_KEPT: Final = "92-96%"
SAME_SEED_INPUT_KEPT: Final = "33-38%"
SAME_SEED_MEASURE: Final = (
    f"on LoRAs trained with the same seed it kept {SAME_SEED_OUTPUT_KEPT} of the update where the "
    f"input side kept {SAME_SEED_INPUT_KEPT} (measured on a few real LoRAs)"
)
