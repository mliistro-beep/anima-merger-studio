"""The training settings a LoRA file declares (`ss_*` keys of sd-scripts and `modelspec.*`).

They are grouped for reading: training (optimizer, learning rates, steps, network, then the
parts of `ss_network_args` of `core.lora_network_args` and the buckets summary of
`core.lora_bucket_info`), dataset
(`core.lora_training_dataset`), noise and timesteps, base model, times and tool. Every value is
untrusted text read by `core.lora_setting` (bounded, no control or invisible characters, numbers
parsed strictly; what does not fit is "not readable", never an exception). The times are UTC
texts (`2025-01-02T04:04:05Z`) of a plausible year (2000 to 2099): sd-scripts writes seconds since
1970, and an ISO 8601 text is accepted too (a text without a zone is taken as UTC). Keys this
reader does not know are listed by name only, bounded, so a newer tool is never silently hidden.

Free texts for people to read (comment, optimizer, model names...) are shown escaped and
shortened (`Setting.shortened`); ids (hashes, the commit), numbers, times and `ss_output_name`
(it is matched against tags) stay strict.

Reliability: these are the settings the training tool DECLARED, not measured on the weights
(probable). `ss_output_name` has been seen to be wrong.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final

from anima_merger.core.analyze_types import NameList, bounded
from anima_merger.core.lora_bucket_info import BUCKET_KEY, bucket_setting
from anima_merger.core.lora_network_args import network_args_settings
from anima_merger.core.lora_setting import Kind, Setting
from anima_merger.core.lora_setting import read_settings as _read
from anima_merger.core.lora_tag_frequency import TAGS_KEY
from anima_merger.core.lora_training_dataset import (
    DATASETS_KEY,
    DIRS_KEY,
    DatasetInfo,
    read_dataset,
)
from anima_merger.core.safety_types import Reliability

OWN_PREFIX: Final = "anima_merger."
STARTED_KEY: Final = "ss_training_started_at"
FINISHED_KEY: Final = "ss_training_finished_at"
MIN_YEAR: Final = 2000
MAX_YEAR: Final = 2099
MAX_TIME_CHARS: Final = 40

SettingSpecs = tuple[tuple[str, Kind], ...]

TRAINING_SPECS: Final[SettingSpecs] = (
    ("ss_optimizer", "display"),
    ("ss_learning_rate", "float"),
    ("ss_unet_lr", "float_or_none"),
    ("ss_text_encoder_lr", "float_list_or_none"),
    ("ss_lr_scheduler", "display"),
    ("ss_lr_warmup_steps", "int"),
    ("ss_num_epochs", "int"),
    ("ss_epoch", "int"),
    ("ss_steps", "int"),
    ("ss_max_train_steps", "int"),
    ("ss_num_batches_per_epoch", "int"),
    ("ss_batch_size_per_device", "int"),
    ("ss_total_batch_size", "int"),
    ("ss_gradient_accumulation_steps", "int"),
    ("ss_gradient_checkpointing", "display"),
    ("ss_seed", "int_or_none"),
    ("ss_mixed_precision", "display"),
    ("ss_max_grad_norm", "float_or_none"),
    ("ss_network_module", "display"),
    ("ss_network_dim", "int"),
    ("ss_network_alpha", "float"),
    ("ss_network_args", "display"),
    ("ss_network_dropout", "float_or_none"),
    ("ss_clip_skip", "int_or_none"),
    ("ss_output_name", "text"),
    ("ss_training_comment", "display"),
)
NOISE_SPECS: Final[SettingSpecs] = (
    ("ss_noise_offset", "float_or_none"),
    ("ss_ip_noise_gamma", "float_or_none"),
    ("ss_adaptive_noise_scale", "float_or_none"),
    ("ss_multires_noise_iterations", "int_or_none"),
    ("ss_multires_noise_discount", "float_or_none"),
    ("ss_timestep_sampling", "display"),
    ("ss_discrete_flow_shift", "float_or_none"),
    ("ss_sigmoid_scale", "float_or_none"),
    ("ss_logit_mean", "float_or_none"),
    ("ss_logit_std", "float_or_none"),
    ("ss_weighting_scheme", "display"),
    ("ss_min_timestep", "int_or_none"),
    ("ss_max_timestep", "int_or_none"),
    ("ss_min_snr_gamma", "float_or_none"),
    ("ss_loss_type", "display"),
    ("ss_huber_c", "float_or_none"),
    ("ss_zero_terminal_snr", "display"),
)
BASE_MODEL_SPECS: Final[SettingSpecs] = (
    ("ss_sd_model_name", "display"),
    ("ss_base_model_version", "display"),
    ("ss_sd_model_hash", "text"),
    ("ss_new_sd_model_hash", "text"),
    ("ss_vae_name", "display"),
    ("ss_vae_hash", "text"),
    ("ss_new_vae_hash", "text"),
)
TOOL_SPECS: Final[SettingSpecs] = (
    ("ss_sd_scripts_commit_hash", "text"),
    ("modelspec.implementation", "display"),
    ("modelspec.implementation_version", "display"),
    ("modelspec.architecture", "display"),
    ("modelspec.date", "display"),
    ("modelspec.title", "display"),
    ("modelspec.prediction_type", "display"),
)

# Keys that are read elsewhere or that describe the file itself (hashes of this file): they are
# not "other" keys.
_ELSEWHERE: Final = frozenset(
    {
        TAGS_KEY,
        DIRS_KEY,
        DATASETS_KEY,
        STARTED_KEY,
        FINISHED_KEY,
        BUCKET_KEY,
        "ss_num_train_images",
        "ss_num_reg_images",
        "ss_resolution",
        "modelspec.resolution",
        "sshs_model_hash",
        "sshs_legacy_hash",
        "modelspec.hash_sha256",
    }
)
_KNOWN: Final = _ELSEWHERE | {
    key for specs in (TRAINING_SPECS, NOISE_SPECS, BASE_MODEL_SPECS, TOOL_SPECS) for key, _ in specs
}

_EPOCH = re.compile(r"[0-9]{1,12}(?:\.[0-9]{1,9})?")


@dataclass(frozen=True)
class TrainingTimes:
    """When the training started and finished (UTC texts), and how long it took.

    `duration_seconds` is None unless both times are readable and finished is not before started.
    """

    started: Setting | None = None
    finished: Setting | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class TrainingInfo:
    """The settings declared in the metadata, grouped (see the module text)."""

    training: tuple[Setting, ...] = ()
    dataset: DatasetInfo = field(default_factory=DatasetInfo)
    noise: tuple[Setting, ...] = ()
    base_model: tuple[Setting, ...] = ()
    times: TrainingTimes = field(default_factory=TrainingTimes)
    tool: tuple[Setting, ...] = ()
    other_keys: NameList = field(default_factory=NameList)  # names only, bounded
    reliability: Reliability = Reliability.PROBABLE


def _plausible(moment: datetime) -> datetime | None:
    return moment if MIN_YEAR <= moment.year <= MAX_YEAR else None


def _moment(text: str) -> datetime | None:
    """The UTC datetime a time text means, or None when it is not a plausible time."""
    if len(text) > MAX_TIME_CHARS or not text.isascii():
        return None
    try:
        if _EPOCH.fullmatch(text):
            return _plausible(datetime.fromtimestamp(float(text), UTC))
        parsed = datetime.fromisoformat(text)
        zoned = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
        return _plausible(zoned.astimezone(UTC))
    except (ValueError, OverflowError, OSError):
        return None


def _time(metadata: Mapping[str, str], key: str) -> tuple[Setting | None, datetime | None]:
    text = metadata.get(key)
    if text is None:
        return None, None
    moment = _moment(text)
    shown = None if moment is None else moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    return Setting(key, shown), moment


def read_times(metadata: Mapping[str, str]) -> TrainingTimes:
    started, begin = _time(metadata, STARTED_KEY)
    finished, end = _time(metadata, FINISHED_KEY)
    long = None
    if begin is not None and end is not None and end >= begin:
        long = (end - begin).total_seconds()
    return TrainingTimes(started, finished, long)


def _training(metadata: Mapping[str, str]) -> tuple[Setting, ...]:
    """The training settings, then the parts of `ss_network_args` and the buckets summary."""
    buckets = bucket_setting(metadata)
    extra = () if buckets is None else (buckets,)
    return _read(metadata, TRAINING_SPECS) + network_args_settings(metadata) + extra


def read_training_info(metadata: Mapping[str, str]) -> TrainingInfo:
    """The grouped settings of a file's metadata; never raises, whatever the metadata holds."""
    unknown = [key for key in metadata if key not in _KNOWN and not key.startswith(OWN_PREFIX)]
    return TrainingInfo(
        training=_training(metadata),
        dataset=read_dataset(metadata),
        noise=_read(metadata, NOISE_SPECS),
        base_model=_read(metadata, BASE_MODEL_SPECS),
        times=read_times(metadata),
        tool=_read(metadata, TOOL_SPECS),
        other_keys=bounded(unknown),
    )
