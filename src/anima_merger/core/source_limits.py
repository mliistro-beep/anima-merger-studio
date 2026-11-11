"""How many models a recipe can name: the one limit shared by merges, bakes and the command line.

No imports, so the command line can use it without loading pydantic (the recipe models need it).
"""

from typing import Final

MAX_SOURCES: Final = 26  # one letter per role, A to Z
MAX_BAKE_LORAS: Final = MAX_SOURCES - 1  # the checkpoint takes one of the places
MAX_MERGE_LORAS: Final = MAX_SOURCES  # a LoRA merge has no checkpoint, so every place is a LoRA
