"""How many models a recipe can name: the one limit shared by merges, bakes and the command line.

No imports, so the command line can use it without loading pydantic (the recipe models need it).
"""

from typing import Final

MAX_SOURCES: Final = 26  # one letter per role, A to Z
MAX_BAKE_LORAS: Final = MAX_SOURCES - 1  # the checkpoint takes one of the places
MAX_MERGE_LORAS: Final = MAX_SOURCES  # a LoRA merge has no checkpoint, so every place is a LoRA

# The biggest random seed of the weights of a merge, for `merge` and `generate --merge` alike (a
# whole number of 64 bits, signed); the command line, the request and the job file all use it.
MAX_RANDOM_SEED: Final = 2**63 - 1
