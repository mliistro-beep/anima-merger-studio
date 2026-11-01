"""Block maps of the real LoRAs (read only): finite, shares sum to 1, the rest is skipped.

Files come from ANIMA_MERGER_TEST_MODELS. Which files must be mapped is decided by the
inspector's verdict (kind lora), never by fixed counts. Times and peak memory go to the test
report with record_property (run with `-rP` or read the junit XML).
"""

import math
import resource
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from anima_merger.core.blockmap import BlockMapResult, LoraBlockMap, SkipReason, block_map_paths
from anima_merger.core.inspect import FileKind
from tests.integration.inspect_real_helpers import real_result
from tests.real_files import safetensors_files

pytestmark = pytest.mark.integration

SHARE_TOLERANCE = 1e-9


def test_every_real_lora_gets_a_valid_map_and_the_rest_is_skipped(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    inspected = {r.path.resolve(): r for r in real_result(real_models_dirs).reports}
    times: dict[Path, float] = {}
    last = [time.perf_counter()]

    def on_map(lora_map: LoraBlockMap) -> None:
        now = time.perf_counter()
        times[lora_map.path.resolve()] = now - last[0]
        last[0] = now

    start = time.perf_counter()
    result: BlockMapResult = block_map_paths(real_models_dirs, on_map=on_map)
    total = time.perf_counter() - start

    wanted = {
        p
        for p, r in inspected.items()
        if r.kind is FileKind.LORA and r.lora is not None and r.lora.min_blocks == 28
    }
    assert wanted, "need real 28-block LoRAs"
    mapped = {m.path.resolve() for m in result.maps}
    skipped = {s.path.resolve(): s for s in result.skipped}
    assert mapped == wanted
    assert set(skipped) == set(inspected) - wanted
    assert set(skipped) | mapped == {p.resolve() for p in safetensors_files(real_models_dirs)}
    for lora_map in result.maps:
        assert math.isfinite(lora_map.dit_norm) and lora_map.dit_norm > 0, lora_map.path
        assert not lora_map.is_null, lora_map.path
        assert math.isfinite(lora_map.text_encoder_norm)
        total_share = math.fsum(c.share for c in lora_map.cells.values())
        assert abs(total_share - 1.0) < SHARE_TOLERANCE, lora_map.path
        assert all(math.isfinite(c.norm) and 0 <= c.share <= 1 for c in lora_map.cells.values())
    reasons = {s.reason for s in skipped.values()}
    assert not reasons & {SkipReason.DAMAGED, SkipReason.UNREADABLE, SkipReason.LORA_REJECTED}
    unsupported = [p for p, r in inspected.items() if r.kind is FileKind.UNSUPPORTED_GENERATION]
    assert all(skipped[p].reason is SkipReason.UNSUPPORTED_GENERATION for p in unsupported)

    record_property("maps", len(result.maps))
    record_property("skipped", len(result.skipped))
    for reason in SkipReason:
        record_property(f"skipped_{reason}", sum(s.reason is reason for s in skipped.values()))
    record_property("total_seconds", round(total, 2))
    for path, seconds in sorted(times.items()):
        record_property(f"seconds_{path.name}", round(seconds, 2))
    record_property("peak_rss_mb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
