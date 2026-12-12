"""Which noise the generator draws for a seed, so that images made with another one can be told.

1 (never written): the starting noise was rounded to bf16 and ER-SDE drew its step noise on the CPU
from `seed + 1`, starting at sigma 0.9999 for every flow shift; the schedule was an exact straight
line before the shift. 2: the noise and the `simple` schedule of ComfyUI (`preview/samplers.py`).
Standard library only: the CLI imports this without torch. Add one whenever a seed
gives another image.
"""

from typing import Final

NOISE_VERSION: Final = 2
