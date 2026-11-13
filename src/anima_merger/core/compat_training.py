"""A hint for the compatibility check: two LoRAs that look like epochs of one training.

LoRAs that share `ss_session_id` or `ss_output_name` (read strictly, see
`core.compat_epochs_meta`) probably come from one training. Used together, epochs of one LoRA add
up the same direction, so the check would show them red; the epoch comparison is the right tool
to choose among them. The hint is a probable claim: a name or a session can be shared by chance.
"""

from collections.abc import Sequence

from anima_merger.core.compat_epochs_meta import EpochMeta, read_epoch_meta
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.safety_types import Code, Finding, Reliability, warning


def _shared(values: Sequence[str | None]) -> set[int]:
    """The positions whose value is shared with another position."""
    seen: dict[str, list[int]] = {}
    for position, value in enumerate(values):
        if value is not None:
            seen.setdefault(value, []).append(position)
    return {p for group in seen.values() if len(group) > 1 for p in group}


def same_training_findings(headers: Sequence[SafetensorsHeader]) -> list[Finding]:
    """One warning naming the LoRAs that seem to be from one training, or none."""
    metas: list[EpochMeta] = [read_epoch_meta(h) for h in headers]
    positions = _shared([m.session_id for m in metas]) | _shared([m.output_name for m in metas])
    if not positions:
        return []
    names = ", ".join(metas[p].name for p in sorted(positions))
    return [
        warning(
            Code.COMPAT_SAME_TRAINING,
            f"the LoRAs {names} look like epochs of the same training (they share the training "
            "session or the output name in their metadata). Epochs of one LoRA add up the same "
            "direction, so this check shows them as conflicting. To choose among the epochs of a "
            "training, use the epoch comparison: anima-merger compat --epochs FOLDER",
            Reliability.PROBABLE,
        )
    ]
