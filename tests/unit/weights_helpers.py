"""Helpers of the weights tests: profiles of the three generations and models read from headers."""

from pathlib import Path

from anima_merger.core.arch import GENERATIONS, AnimaModel, ArchProfile, build_profile, detect_anima
from tests.unit.arch_helpers import add_connector, header_of

BLOCK_COUNTS = (28, 40, 52)
ADVICE_WORDS = (
    "Use ",
    "Choose ",
    "Give ",
    "Write ",
    "Check ",
    "Pick ",
    "Convert ",
    "Remove ",
    "Save ",
    "Put ",
    "Keep ",
    "Apply ",
    "Generate ",
    "Open ",
    "Mix ",
    "Re-",
    "Leave ",
    "Trust ",
)


def profile_of(blocks: int) -> ArchProfile:
    return build_profile(GENERATIONS[blocks])


def model_of(tmp_path: Path, blocks: int, *, connector: bool = False) -> AnimaModel:
    """A model read from a synthetic header with the real layout of that generation."""
    header = header_of(
        tmp_path / f"m{blocks}.safetensors",
        add_connector if connector else None,
        blocks=blocks,
    )
    return detect_anima(header)


def advice_smoke_check(text: str) -> bool:
    """Smoke test only: some sentence starts with an imperative. The exact advice is asserted in
    test_advice_safety.py and test_advice_weights.py; do not extend the verb list."""
    return any(f". {word}" in text or text.startswith(word) for word in ADVICE_WORDS)
