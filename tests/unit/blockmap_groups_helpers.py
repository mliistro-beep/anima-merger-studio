"""Helpers of the block map group tests: cell keys, synthetic maps and label tables."""

from pathlib import Path

from anima_merger.core.blockmap import CellKey, LoraBlockMap
from anima_merger.core.blockmap.labels import LabelRow, LoraLabels

MLP0 = CellKey.main(0, "mlp")
MLP1 = CellKey.main(1, "mlp")
ATTN0 = CellKey.main(0, "self_attn")
ADALN0 = CellKey.main(0, "adaln")
EXTRA = CellKey.of_group("final_layer")


def mk(
    path: str,
    energies: dict[CellKey, float],
    *,
    fmt: str = "kohya",
    rank_max: int = 8,
    te: int = 0,
    dit_rank_max: int | None = None,
) -> LoraBlockMap:
    return LoraBlockMap.from_energies(
        Path(path),
        fmt,  # type: ignore[arg-type]
        28,
        {key: (1, energy) for key, energy in energies.items()},
        text_encoder_modules=te,
        text_encoder_energy=1.0 if te else 0.0,
        rank_min=1,
        rank_max=rank_max,
        dit_rank_max=dit_rank_max,
    )


def labels_of(*rows: tuple[str, str]) -> LoraLabels:
    return LoraLabels(
        rows=tuple(LabelRow(path=Path(p), type=t) for p, t in rows),
        sha256="0" * 64,
        source=Path("/l.csv"),
    )
