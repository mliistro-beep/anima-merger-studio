"""The result of recognizing an Anima checkpoint: prefix, profile and per-key information."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.arch.layout import Component, Kind
from anima_merger.core.arch.profile import ArchProfile, VariantSpec

# Prefixes seen in real files: sd-scripts and the base/2.9B/3.8B models, and the aesthetic model.
PREFIXES = ("net.", "model.diffusion_model.")
# ComfyUI tells Anima from plain Cosmos-Predict2 by this key (under the prefix).
MARKER_KEY = "llm_adapter.blocks.0.cross_attn.q_proj.weight"


def strip_prefix(key: str, prefix: str) -> str:
    """The canonical key of a file key; ValueError if the key does not start with `prefix`."""
    if not key.startswith(prefix):
        raise ValueError(f"key {key[:80]!r} does not start with the prefix {prefix!r}")
    return key[len(prefix) :]


def add_prefix(canonical: str, prefix: str) -> str:
    """The key as written in a file with the given prefix."""
    return prefix + canonical


@dataclass(frozen=True)
class KeyInfo:
    """Classification of one tensor of a checkpoint."""

    key: str  # as in the file
    canonical: str  # without the prefix
    # x_embedder, t_embedder, llm_adapter, blocks.N, final_layer, pos_embedder or an opaque group
    group: str
    block: int | None  # index of the main block; None outside the main blocks
    component: Component | None  # main blocks only: self_attn, cross_attn, mlp, adaln
    kind: Kind  # linear, norm, bias, embedding, buffer; opaque for an opaque group


@dataclass(frozen=True, eq=False)
class AnimaModel:
    """An Anima checkpoint recognized and validated from its header.

    Compared and hashed by identity (`eq=False`): `keys` is a read-only mapping, which has no
    value hash. Two results for the same file are two objects; compare `path` for the file.
    """

    path: Path
    prefix: str
    profile: ArchProfile
    dtypes: tuple[str, ...]  # sorted set of the dtypes found; informational
    keys: Mapping[str, KeyInfo]  # by file key, in file order

    @property
    def block_count(self) -> int:
        return self.profile.block_count

    @property
    def generation(self) -> str:
        return self.profile.name

    @property
    def variant(self) -> VariantSpec | None:
        """The optional variant of the generation that this file has (None for a plain one)."""
        return self.profile.variant

    @property
    def preserved_keys(self) -> tuple[str, ...]:
        """File keys of the preserved groups: an output must never drop them."""
        groups = self.profile.preserved_groups
        return tuple(key for key, info in self.keys.items() if info.group in groups)

    def canonical(self, key: str) -> str:
        return strip_prefix(key, self.prefix)

    def file_key(self, canonical: str) -> str:
        return add_prefix(canonical, self.prefix)
