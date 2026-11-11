"""The results of `analyze_checkpoint`: frozen, plain data, no torch.

Every list that a file can make long is bounded: a `NameList` keeps the exact total and at most
`MAX_LISTED` names, and the metadata keeps at most `MAX_META_ITEMS` entries per kind (with the
exact totals), so a hostile file (200000 tensors with NaN, thousands of metadata keys) can never
make an enormous report. Text that comes from the file (tensor names, metadata keys and values)
is stored escaped and shortened (`escape_for_record`): safe to print, to put in JSON and in CSV.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from anima_merger.core.escape import escape_for_record
from anima_merger.core.recipe_lora_merge import AnyRecipe

MAX_LISTED: Final = 20
MAX_META_ITEMS: Final = 50
MAX_META_KEY_CHARS: Final = 80
MAX_META_VALUE_CHARS: Final = 200
MAX_NAME_CHARS: Final = 120
# The dtypes whose values are numbers of the model (the ones the reader converts to float32).
FLOAT_DTYPES: Final = frozenset({"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"})


def shown_name(name: str) -> str:
    """A tensor name as the reports show it: escaped and at most `MAX_NAME_CHARS` long."""
    return escape_for_record(name, limit=MAX_NAME_CHARS)


@dataclass(frozen=True)
class DtypeCount:
    dtype: str
    tensors: int
    parameters: int


@dataclass(frozen=True)
class GroupCount:
    """`blocks` stands for all the main blocks together; the other groups are the file's own."""

    group: str
    tensors: int
    parameters: int


@dataclass(frozen=True)
class NameList:
    """The exact number of names, and the first few of them (escaped, shortened)."""

    total: int = 0
    shown: tuple[str, ...] = ()

    @property
    def omitted(self) -> int:
        return self.total - len(self.shown)


@dataclass(frozen=True)
class MetaItem:
    """One metadata entry, key and value escaped and shortened."""

    key: str
    value: str


@dataclass(frozen=True)
class MetadataSplit:
    """The metadata of a file in three parts.

    `recipe` is this app's own recipe, read and validated; `recipe_problem` says why a recipe
    that is there could not be read. `training` holds the keys that start with `ss_` (written by
    the training tools); `others` all the rest. Both are what the file states, not verified.
    """

    recipe: AnyRecipe | None = None
    recipe_problem: str | None = None
    training: tuple[MetaItem, ...] = ()
    training_total: int = 0
    others: tuple[MetaItem, ...] = ()
    others_total: int = 0


@dataclass(frozen=True)
class Rejection:
    """Why the structure check refused a file that looks like an Anima checkpoint."""

    error_type: str
    message: str


@dataclass(frozen=True)
class NormRow:
    """The L2 norm of the weights of a main block (`block` set) or of another group."""

    label: str
    block: int | None
    tensors: int
    parameters: int
    l2_norm: float


@dataclass(frozen=True)
class WeightScan:
    """What reading all the weights found.

    `non_finite` and `zero` count tensors (names bounded); `nan_values` and `inf_values` count
    values. A tensor with a NaN or an infinity is in `non_finite` only, never in `zero`. Norms
    ignore the non-finite values.

    `too_large` counts the F64 tensors that hold a finite value above the float32 range (about
    3.4e38): this app does its math in float32, so such a value cannot be used as it is, but
    the file is not necessarily damaged. A tensor that also has a real NaN or infinity is in
    `non_finite` only. The values are left out of the norms like the non-finite ones.
    """

    tensors_read: int
    tensors_skipped: int  # stored in a dtype that is not a weight dtype (integers...)
    non_finite: NameList
    nan_values: int
    inf_values: int
    too_large: NameList  # finite F64 values past the float32 range: not damage, see below
    too_large_values: int
    zero: NameList
    norms: tuple[NormRow, ...]


@dataclass(frozen=True)
class CheckpointAnalysis:
    """Everything `analyze_checkpoint` found about one file.

    For a file the structure check rejected, `rejection` says why and the fields that need a
    recognized layout (`generation`, `variant`, `prefix`, and `block_count` unless the keys show
    it) may be None; the facts of the header (size, counts, dtypes, metadata) are always there.
    `scan` is None when the weights were not read (`read_weights=False`) and for a rejected file.
    """

    file_name: str
    size_bytes: int
    tensor_count: int
    parameter_count: int
    dtypes: tuple[DtypeCount, ...]
    generation: str | None
    block_count: int | None
    variant: str | None
    prefix: str | None
    groups: tuple[GroupCount, ...]
    missing_keys: NameList
    extra_keys: NameList
    metadata: MetadataSplit
    rejection: Rejection | None
    scan: WeightScan | None

    @property
    def mixed_float_dtypes(self) -> bool:
        """True when more than one float dtype is stored: information, not an error (real files
        may keep some tensors in another precision)."""
        return sum(1 for item in self.dtypes if item.dtype in FLOAT_DTYPES) > 1


def bounded(names: Iterable[str]) -> NameList:
    """The names sorted: the exact total and the first `MAX_LISTED`, each escaped and shortened."""
    ordered = sorted(names)
    return NameList(len(ordered), tuple(shown_name(name) for name in ordered[:MAX_LISTED]))
