"""Helpers of the `generate` tests: a scratch home with ready models, tiny checkpoints and LoRAs,
and a fake child process that says what the real script says."""

import hashlib
import os
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pytest

from anima_merger import cli_generate
from anima_merger.cli_generate_plan import Hooks
from anima_merger.preview.command import Launch
from anima_merger.preview.run_process import Child
from anima_merger.runtime import model_catalog
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import verify_model_file
from anima_merger.runtime.settings import Settings, load_settings, save_settings, with_linked_model
from tests.synthetic import write_checkpoint, write_lora

ENCODER_BYTES = b"text encoder bytes"
VAE_BYTES = b"vae bytes"
ENCODER = CatalogModel(
    "text_encoder",
    "Text encoder Qwen3 0.6B",
    "encoder.safetensors",
    len(ENCODER_BYTES),
    hashlib.sha256(ENCODER_BYTES).hexdigest(),
)
VAE = CatalogModel(
    "vae", "VAE", "vae.safetensors", len(VAE_BYTES), hashlib.sha256(VAE_BYTES).hexdigest()
)
NOW = datetime(2026, 11, 15, 10, 30, 5)
FREE_GPU_MIB = 11000
FREE_RAM_MIB = 16000
STEP_LINES = ("STEP: 1/2", "STEP: 2/2")


def make_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch home with a tiny catalog, a complete runtime and fixed memory and time."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setattr(model_catalog, "CATALOG", (ENCODER, VAE))
    monkeypatch.setattr("anima_merger.cli_generate_plan.install_pending", lambda *a: False)
    monkeypatch.setattr(
        cli_generate, "_HOOKS", Hooks(lambda: NOW, lambda index: FREE_GPU_MIB, lambda: FREE_RAM_MIB)
    )
    return tmp_path


def settings_path(home: Path) -> Path:
    return home / "config" / "anima-merger-studio" / "settings.json"


def data_dir(home: Path) -> Path:
    return home / "share" / "anima-merger-studio"


def link_models(home: Path, *, vae: bool = True, encoder: bool = True) -> tuple[Path, Path]:
    """Write the two model files and link them in the settings."""
    folder = home / "models-linked"
    folder.mkdir(exist_ok=True)
    encoder_path = folder / "encoder.safetensors"
    vae_path = folder / "vae.safetensors"
    encoder_path.write_bytes(ENCODER_BYTES)
    vae_path.write_bytes(VAE_BYTES)
    path = settings_path(home)
    settings: Settings = load_settings(path)
    if encoder:
        settings = with_linked_model(settings, verify_model_file(ENCODER, encoder_path))
    if vae:
        settings = with_linked_model(settings, verify_model_file(VAE, vae_path))
    save_settings(path, settings)
    return encoder_path, vae_path


def checkpoint(folder: Path, name: str = "anima.safetensors", blocks: int = 28) -> Path:
    return write_checkpoint(folder / name, blocks=blocks)


def lora(
    folder: Path,
    name: str = "style.safetensors",
    blocks: int = 28,
    **options: object,
) -> Path:
    return write_lora(folder / name, blocks=blocks, **options)  # type: ignore[arg-type]


@dataclass
class FakeChild:
    """A child that says `lines`, ends with `code` and, when it succeeds, leaves the image."""

    lines_said: Sequence[str]
    code: int = 0
    interrupt: bool = False
    on_end: Callable[[], None] = lambda: None
    stopped_with: list[float] = field(default_factory=list)

    def lines(self) -> Generator[str]:
        yield from self.lines_said
        if self.interrupt:
            raise KeyboardInterrupt
        self.on_end()

    def wait(self) -> int:
        return self.code

    def stop(self, grace_s: float) -> None:
        self.stopped_with.append(grace_s)


class Spawner:
    """Replaces the process starter: keeps the launches and the children it made."""

    def __init__(self, make_child: Callable[[Launch], Child]) -> None:
        self._make_child = make_child
        self.launches: list[Launch] = []
        self.children: list[Child] = []

    def __call__(self, launch: Launch) -> Child:
        self.launches.append(launch)
        child = self._make_child(launch)
        self.children.append(child)
        return child


def output_of(launch: Launch) -> Path:
    arguments = launch.arguments
    return Path(arguments[arguments.index("--output") + 1])


def success_child(launch: Launch) -> FakeChild:
    """What the real script does on success: the image is written, then named."""
    output = output_of(launch)

    def save() -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.name + ".partial")
        partial.write_bytes(b"png")
        os.link(partial, output)
        partial.unlink()

    return FakeChild(
        [
            f"INFO: {FREE_GPU_MIB} MiB of GPU memory free, {FREE_RAM_MIB} MiB of RAM available",
            "PROFILE: standard",
            *STEP_LINES,
            f"IMAGE: {output}",
        ],
        on_end=save,
    )


def use_spawner(
    monkeypatch: pytest.MonkeyPatch, make_child: Callable[[Launch], Child] = success_child
) -> Spawner:
    spawner = Spawner(make_child)
    monkeypatch.setattr(cli_generate, "_SPAWN", spawner)
    return spawner
