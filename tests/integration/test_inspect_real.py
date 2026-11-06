"""The inspector on the real model files, checked file by file against tests/real_files.py.

Files are found through ANIMA_MERGER_TEST_MODELS. The expectations come from the independent
classification of the headers (checkpoint_prefix, count_blocks, lora_spec...), never from fixed
counts: LoRAs get added to the collection. When the variable is set, a kind of file that is
missing is a failure, not a skip. Only headers and alpha scalars are read.
"""

import csv
import math
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from anima_merger.core.inspect import (
    CSV_COLUMNS,
    FileKind,
    FileReport,
    InspectResult,
    write_csv,
)
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor import read_scalars
from tests.integration.inspect_real_helpers import real_result
from tests.real_files import (
    LoraSpec,
    checkpoint_prefix,
    connector_keys,
    count_blocks,
    is_text_encoder,
    lora_spec,
    real_headers,
    safetensors_files,
)

pytestmark = pytest.mark.integration

SCRIPT = Path(sys.executable).parent / "anima-merger"
SCRATCH = Path.home() / ".cache" / "anima-merger-dev" / "pytest"
ALPHA_TOLERANCE = 0.01  # the rule of ParsedLora.metadata_alpha_disagrees (BF16 rounding)
PLAIN_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
DOWN_SUFFIXES = (".lora_down.weight", ".lora_A.weight")
# Independent of the code under test: the block counts of the Anima generations, written by hand.
# A LoRA is of the smallest generation that has its highest block; the base one has no suffix.
BASE_BLOCKS = 28
GENERATION_BLOCKS = (28, 40, 52)
MAIN_BLOCK = re.compile(r"^(?:lora_unet_|diffusion_model\.)blocks[_.]\d+[_.]")


def by_real_path(result: InspectResult) -> dict[Path, FileReport]:
    return {report.path.resolve(): report for report in result.reports}


def headers_by_path(dirs: tuple[Path, ...]) -> dict[Path, SafetensorsHeader]:
    return {h.path.resolve(): h for h in real_headers(dirs)}


def lora_modules(header: SafetensorsHeader) -> list[str]:
    """The key stems of every module that has a down tensor."""
    return [k.removesuffix(s) for k in header.tensors for s in DOWN_SUFFIXES if k.endswith(s)]


def expected_ranks(header: SafetensorsHeader) -> list[int]:
    return [info.shape[0] for k, info in header.tensors.items() if k.endswith(DOWN_SUFFIXES)]


def expected_group(spec: LoraSpec, header: SafetensorsHeader) -> str:
    extra = any(
        not MAIN_BLOCK.match(stem)
        for stem in lora_modules(header)
        if not stem.startswith("lora_te_")
    )
    features = [
        name
        for name, on in (
            ("adaln", spec.modules == "with_adaln"),
            ("extra", extra),
            ("te", spec.text_encoder),
        )
        if on
    ]
    group = "+".join([spec.fmt, *features])
    blocks = next(n for n in GENERATION_BLOCKS if spec.highest_block < n)
    return group if blocks == BASE_BLOCKS else f"{group}-{blocks}"


def written_alpha(header: SafetensorsHeader) -> float | None:
    text = header.metadata.get("ss_network_alpha")
    if text is None or not PLAIN_DECIMAL.fullmatch(text):
        return None
    return float(text)


def applied_alphas(header: SafetensorsHeader) -> list[float]:
    """The alpha tensor of each module, or its rank when it has none (what ComfyUI applies)."""
    stored = read_scalars(header, [k for k in header.tensors if k.endswith(".alpha")])
    ranks = {
        k.removesuffix(s): info.shape[0]
        for k, info in header.tensors.items()
        for s in DOWN_SUFFIXES
        if k.endswith(s)
    }
    return [stored.get(stem + ".alpha", rank) for stem, rank in ranks.items()]


def expected_disagrees(header: SafetensorsHeader) -> bool:
    written = written_alpha(header)
    if written is None:
        return False
    return any(
        not math.isclose(a, written, rel_tol=ALPHA_TOLERANCE, abs_tol=0.0)
        for a in applied_alphas(header)
    )


def expected_kind(header: SafetensorsHeader) -> tuple[FileKind, str | None]:
    """(kind, group or None when the group is checked separately) from the independent view."""
    prefix = checkpoint_prefix(header)
    if prefix is not None:
        return FileKind.CHECKPOINT, None
    if is_text_encoder(header):
        return FileKind.TEXT_ENCODER, "text-encoder-qwen3-0.6b"
    if lora_spec(header) is not None:
        return FileKind.LORA, None
    return FileKind.NOT_ANIMA, "not-anima"


def test_every_real_file_is_reported_once(real_models_dirs: tuple[Path, ...]) -> None:
    result = real_result(real_models_dirs)
    wanted = {p.resolve() for p in safetensors_files(real_models_dirs)}
    assert wanted, "need real model files"
    reported = Counter(report.path.resolve() for report in result.reports)
    assert set(reported) == wanted
    assert [p for p, n in reported.items() if n > 1] == []


def test_no_real_file_is_rejected_or_unreadable(real_models_dirs: tuple[Path, ...]) -> None:
    bad = {FileKind.UNREADABLE, FileKind.LORA_REJECTED, FileKind.CHECKPOINT_REJECTED}
    problems = [
        f"{r.path}: {r.kind} {r.error_type}: {r.message}"
        for r in real_result(real_models_dirs).reports
        if r.kind in bad
    ]
    assert not problems, "\n".join(problems)


def test_kind_and_group_follow_the_independent_classification(
    real_models_dirs: tuple[Path, ...],
) -> None:
    reports = by_real_path(real_result(real_models_dirs))
    problems = []
    for path, header in headers_by_path(real_models_dirs).items():
        kind, group = expected_kind(header)
        report = reports[path]
        if report.kind != kind or (group is not None and report.group != group):
            problems.append(f"{path}: {report.kind}/{report.group}, expected {kind}/{group}")
    assert not problems, "\n".join(problems)


def test_checkpoints_carry_the_header_facts(
    real_models_dirs: tuple[Path, ...],
) -> None:
    reports = by_real_path(real_result(real_models_dirs))
    problems = []
    for path, header in headers_by_path(real_models_dirs).items():
        prefix = checkpoint_prefix(header)
        if prefix is None:
            continue
        detail = reports[path].checkpoint
        blocks = count_blocks(header, prefix)
        has_variant = bool(connector_keys(header, prefix))
        if detail is None:
            problems.append(f"{path}: no checkpoint detail")
            continue
        found = (detail.block_count, detail.variant is not None)
        if found != (blocks, has_variant):
            problems.append(f"{path}: {found}, header says {(blocks, has_variant)}")
        suffix = f"-{detail.variant}" if has_variant else ""
        if detail.prefix != prefix or reports[path].group != f"checkpoint-{blocks}{suffix}":
            problems.append(f"{path}: prefix {detail.prefix}, group {reports[path].group}")
    assert not problems, "\n".join(problems)


def test_loras_agree_with_the_independent_description(real_models_dirs: tuple[Path, ...]) -> None:
    reports = by_real_path(real_result(real_models_dirs))
    problems = []
    for path, header in headers_by_path(real_models_dirs).items():
        spec = lora_spec(header)
        if spec is None or expected_kind(header)[0] != FileKind.LORA:
            continue
        report, lora = reports[path], reports[path].lora
        if lora is None:
            problems.append(f"{path}: no LoRA detail")
            continue
        ranks = expected_ranks(header)
        found = (
            lora.file_format,
            lora.has_adaln,
            lora.text_encoder_modules > 0,
            report.group,
            lora.rank_min,
            lora.rank_max,
            lora.metadata_alpha,
            lora.metadata_alpha_disagrees,
        )
        wanted = (
            spec.fmt,
            spec.modules == "with_adaln",
            spec.text_encoder,
            expected_group(spec, header),
            min(ranks),
            max(ranks),
            written_alpha(header),
            expected_disagrees(header),
        )
        if found != wanted:
            problems.append(f"{path}: reported {found}, header says {wanted}")
    assert not problems, "\n".join(problems)


def test_every_kind_of_file_is_present(real_models_dirs: tuple[Path, ...]) -> None:
    reports = real_result(real_models_dirs).reports
    kinds = Counter(str(r.kind) for r in reports)
    for r in reports:
        if r.lora is not None:
            kinds[f"lora {r.lora.file_format}"] += 1
            kinds["lora metadata alpha disagrees"] += r.lora.metadata_alpha_disagrees
            kinds["lora metadata alpha agrees"] += (
                r.lora.metadata_alpha is not None and not r.lora.metadata_alpha_disagrees
            )
    wanted = [
        "checkpoint",
        "lora",
        "lora kohya",
        "lora peft",
        "text_encoder",
        "not_anima",
        "lora metadata alpha disagrees",
        "lora metadata alpha agrees",
    ]
    missing = [kind for kind in wanted if not kinds[kind]]
    assert not missing, f"no real file of these kinds: {missing}; found {dict(kinds)}"


@pytest.fixture
def scratch_csv() -> Iterator[Path]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    dest = SCRATCH / "inspect_real.csv"
    dest.unlink(missing_ok=True)
    yield dest
    dest.unlink(missing_ok=True)


def test_the_csv_has_one_complete_row_per_report(
    real_models_dirs: tuple[Path, ...], scratch_csv: Path
) -> None:
    result = real_result(real_models_dirs)
    write_csv(result, scratch_csv)
    with scratch_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == len(result.reports) + 1
    assert all(len(row) == len(CSV_COLUMNS) for row in rows)
    index = {name: CSV_COLUMNS.index(name) for name in ("path", "kind", "group")}
    for row, report in zip(rows[1:], result.reports, strict=True):
        assert row[index["path"]] == str(report.path)
        assert row[index["kind"]] == str(report.kind)
        assert row[index["group"]] == report.group


def test_the_script_summary_matches_the_counts_by_group(
    real_models_dirs: tuple[Path, ...],
) -> None:
    assert SCRIPT.exists(), f"{SCRIPT} is missing: pip install -e '.[dev]'"
    done = subprocess.run(  # noqa: S603  (fixed script path, argument list, no shell)
        [str(SCRIPT), "inspect", *map(str, real_models_dirs), "--summary-only"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    block = lines[lines.index("By group:") + 1 : lines.index("By kind:")]
    shown = {line.split()[0]: int(line.split()[-1]) for line in block}
    assert shown == dict(real_result(real_models_dirs).counts_by_group())
