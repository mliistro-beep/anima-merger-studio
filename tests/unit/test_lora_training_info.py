"""read_training_info: the ss_* settings grouped for reading, every value untrusted text."""

import dataclasses
import json
from collections.abc import Mapping

import pytest

from anima_merger.core.lora_setting import Setting
from anima_merger.core.lora_training_info import read_training_info
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.safety_types import Reliability

FULL = {
    "ss_optimizer": "AdamW8bit",
    "ss_learning_rate": "0.0001",
    "ss_unet_lr": "0.0001",
    "ss_text_encoder_lr": "None",
    "ss_lr_scheduler": "cosine",
    "ss_lr_warmup_steps": "100",
    "ss_num_epochs": "10",
    "ss_epoch": "10",
    "ss_steps": "2500",
    "ss_max_train_steps": "2500",
    "ss_num_batches_per_epoch": "250",
    "ss_gradient_accumulation_steps": "1",
    "ss_seed": "42",
    "ss_mixed_precision": "bf16",
    "ss_network_module": "networks.lora_anima",
    "ss_network_dim": "32",
    "ss_network_alpha": "16.0",
    "ss_network_args": "{'train_norm': True}",
    "ss_network_dropout": "None",
    "ss_output_name": "acl_v1",
    "ss_noise_offset": "0.0357",
    "ss_multires_noise_iterations": "None",
    "ss_min_snr_gamma": "5.0",
    "ss_timestep_sampling": "sigmoid",
    "ss_discrete_flow_shift": "3.0",
    "ss_sigmoid_scale": "1.0",
    "ss_logit_mean": "0.0",
    "ss_logit_std": "1.0",
    "ss_weighting_scheme": "none",
    "ss_huber_c": "0.1",
    "ss_sd_model_name": "anima-base.safetensors",
    "ss_base_model_version": "anima",
    "ss_sd_model_hash": "abc123",
    "ss_sd_scripts_commit_hash": "9f8e7d6",
    "modelspec.implementation": "https://example.invalid/sd-scripts",
    "ss_training_started_at": "1735787045.5",
    "ss_training_finished_at": "1735790645.5",
    "ss_num_train_images": "250",
    "ss_dataset_dirs": json.dumps({"10_acl": {"n_repeats": 10, "img_count": 25}}),
    "modelspec.resolution": "1024x1024",
}


def pairs(settings: tuple[Setting, ...]) -> dict[str, str | None]:
    return {s.key: s.value for s in settings}


def test_a_file_without_training_keys_gives_empty_groups() -> None:
    info = read_training_info({})
    assert info.training == () and info.noise == () and info.base_model == () and info.tool == ()
    assert info.times.started is None and info.times.finished is None
    assert info.times.duration_seconds is None
    assert info.dataset.folders_readable is None
    assert info.other_keys.total == 0


def test_the_settings_are_grouped_for_reading() -> None:
    info = read_training_info(FULL)
    training = pairs(info.training)
    assert training.get("ss_optimizer") == "AdamW8bit"
    assert training.get("ss_learning_rate") == "0.0001"
    assert training.get("ss_text_encoder_lr") == "None"
    assert training.get("ss_network_dim") == "32" and training.get("ss_network_alpha") == "16"
    assert training.get("ss_network_args") == "{'train_norm': True}"
    assert training.get("ss_output_name") == "acl_v1" and training.get("ss_seed") == "42"
    assert [s.key for s in info.training][:3] == ["ss_optimizer", "ss_learning_rate", "ss_unet_lr"]
    noise = pairs(info.noise)
    assert (
        noise.get("ss_noise_offset") == "0.0357" and noise.get("ss_timestep_sampling") == "sigmoid"
    )
    assert (
        noise.get("ss_discrete_flow_shift") == "3"
        and noise.get("ss_multires_noise_iterations") == "None"
    )
    assert noise.get("ss_weighting_scheme") == "none" and noise.get("ss_huber_c") == "0.1"
    assert pairs(info.base_model) == {
        "ss_sd_model_name": "anima-base.safetensors",
        "ss_base_model_version": "anima",
        "ss_sd_model_hash": "abc123",
    }
    assert pairs(info.tool) == {
        "ss_sd_scripts_commit_hash": "9f8e7d6",
        "modelspec.implementation": "https://example.invalid/sd-scripts",
    }
    assert info.dataset.resolution == "1024x1024"
    assert pairs(info.dataset.settings) == {"ss_num_train_images": "250"}
    assert info.dataset.folders[0].repeats == 10 and info.dataset.folders[0].images == 25


def test_the_settings_are_declared_by_the_tool_so_they_are_probable() -> None:
    assert read_training_info(FULL).reliability is Reliability.PROBABLE


def test_a_value_that_cannot_be_read_is_kept_as_not_readable_and_does_not_raise() -> None:
    info = read_training_info(
        {"ss_learning_rate": "fast", "ss_seed": "-1", "ss_output_name": "bad\x07", "ss_epoch": "3"}
    )
    got = pairs(info.training)
    assert got == {
        "ss_learning_rate": None,
        "ss_epoch": "3",
        "ss_seed": None,
        "ss_output_name": None,
    }


def test_the_times_are_utc_texts_and_the_duration_is_their_difference() -> None:
    times = read_training_info(FULL).times
    assert times.started == Setting("ss_training_started_at", "2025-01-02T03:04:05Z")
    assert times.finished == Setting("ss_training_finished_at", "2025-01-02T04:04:05Z")
    assert times.duration_seconds == pytest.approx(3600.0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2025-03-04T05:06:07Z", "2025-03-04T05:06:07Z"),
        ("2025-03-04T07:06:07+02:00", "2025-03-04T05:06:07Z"),
        ("2025-03-04T05:06:07", "2025-03-04T05:06:07Z"),  # no zone: taken as UTC
        ("2025-03-04 05:06:07", "2025-03-04T05:06:07Z"),
        ("0", None),  # 1970
        ("1735787045", "2025-01-02T03:04:05Z"),
        ("99999999999", None),  # year 5138
        ("-5", None),
        ("nan", None),
        ("yesterday", None),
        ("2025-13-45T00:00:00Z", None),
        ("1999-12-31T23:59:59Z", None),
        ("2100-01-01T00:00:00Z", None),
        ("2025-03-04T05:06:07Z\n", None),
        ("2025" + "-" * 100, None),
    ],
)
def test_times_are_read_strictly(text: str, expected: str | None) -> None:
    times = read_training_info({"ss_training_started_at": text}).times
    assert times.started == Setting("ss_training_started_at", expected)


def test_the_duration_needs_two_readable_times_in_order() -> None:
    both = {
        "ss_training_started_at": "1735790645",
        "ss_training_finished_at": "1735787045",
    }
    assert read_training_info(both).times.duration_seconds is None  # finished before started
    only = {"ss_training_started_at": "1735790645"}
    assert read_training_info(only).times.duration_seconds is None
    bad = {"ss_training_started_at": "1735787045", "ss_training_finished_at": "soon"}
    assert read_training_info(bad).times.duration_seconds is None


def test_unknown_keys_are_listed_by_name_only_and_bounded() -> None:
    metadata = {f"zz_key_{n:03d}": "secret value" for n in range(30)}
    metadata.update({"ss_epoch": "1", "ss_bad\x07key": "v"})
    info = read_training_info(metadata)
    assert info.other_keys.total == 31
    assert len(info.other_keys.shown) == 20
    assert "secret value" not in " ".join(info.other_keys.shown)
    all_names = read_training_info({"ss_bad\x07key": "v"}).other_keys.shown
    assert all_names == ("ss_bad<U+0007>key",)


def test_keys_read_elsewhere_or_owned_by_this_app_are_not_other() -> None:
    metadata = {
        RECIPE_KEY: "{}",
        "anima_merger.remapped_to_blocks": "40",
        "ss_tag_frequency": "{}",
        "ss_dataset_dirs": "{}",
        "ss_datasets": "[]",
        "ss_training_started_at": "1735787045",
        "ss_resolution": "(512, 512)",
        "sshs_model_hash": "x",
        "modelspec.hash_sha256": "x",
        "ss_epoch": "1",
        "ss_new_thing": "1",
    }
    assert read_training_info(metadata).other_keys.shown == ("ss_new_thing",)


def test_a_huge_display_value_is_shortened_and_marked() -> None:
    info = read_training_info({"ss_optimizer": "x" * 5_000_000})
    (setting,) = info.training
    assert setting.shortened is True and setting.value is not None and len(setting.value) == 300


def test_a_comment_with_newlines_and_escape_characters_is_shown_escaped() -> None:
    comment = ("line\n" * 300) + "\x1b[31m"
    info = read_training_info({"ss_training_comment": comment, "ss_network_args": "a\x1bb"})
    got = {s.key: s for s in info.training}
    shown = got["ss_training_comment"]
    assert shown.shortened is True and shown.value is not None and len(shown.value) == 300
    assert "\n" not in shown.value and "\x1b" not in shown.value and "<U+000A>" in shown.value
    assert got["ss_network_args"].value == "a<U+001B>b" and not got["ss_network_args"].shortened


def test_ids_and_the_output_name_stay_strict() -> None:
    info = read_training_info(
        {
            "ss_sd_model_hash": "ab\ncd",
            "ss_sd_scripts_commit_hash": "x" * 400,
            "ss_output_name": "a\x1bb",
        }
    )
    assert pairs(info.base_model) == {"ss_sd_model_hash": None}
    assert pairs(info.tool) == {"ss_sd_scripts_commit_hash": None}
    assert pairs(info.training) == {"ss_output_name": None}


def test_the_result_is_frozen() -> None:
    info = read_training_info(FULL)
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.reliability = Reliability.CERTAIN  # type: ignore[misc]


def test_the_input_is_not_changed() -> None:
    metadata: Mapping[str, str] = dict(FULL)
    read_training_info(metadata)
    assert metadata == FULL


def test_the_learning_rates_of_two_text_encoders_are_readable() -> None:
    info = read_training_info({"ss_text_encoder_lr": "[1.0, 1.0]"})
    assert pairs(info.training) == {"ss_text_encoder_lr": "[1, 1]"}


def test_the_modelspec_keys_of_the_tool_are_read() -> None:
    info = read_training_info(
        {
            "modelspec.implementation_version": "sd-scripts/690ea7f",
            "modelspec.architecture": "anima-preview/lora",
            "modelspec.date": "2026-10-20T21:12:58",
        }
    )
    assert pairs(info.tool) == {
        "modelspec.implementation_version": "sd-scripts/690ea7f",
        "modelspec.architecture": "anima-preview/lora",
        "modelspec.date": "2026-10-20T21:12:58",
    }
    assert info.other_keys.total == 0


@pytest.mark.parametrize(
    "text", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00", "0001-01-01T00:00:00Z"]
)
def test_extreme_dates_with_a_zone_are_not_readable_and_do_not_raise(text: str) -> None:
    times = read_training_info(
        {"ss_training_started_at": text, "ss_training_finished_at": text}
    ).times
    assert times.started == Setting("ss_training_started_at", None)
    assert times.finished == Setting("ss_training_finished_at", None)
    assert times.duration_seconds is None


def test_the_fields_of_newer_sd_scripts_are_read() -> None:
    info = read_training_info(
        {
            "ss_clip_skip": "None",
            "ss_ip_noise_gamma": "0.1",
            "ss_new_vae_hash": "f00d",
            "modelspec.title": "My LoRA",
            "modelspec.prediction_type": "flow",
        }
    )
    assert pairs(info.training) == {"ss_clip_skip": "None"}
    assert pairs(info.noise) == {"ss_ip_noise_gamma": "0.1"}
    assert pairs(info.base_model) == {"ss_new_vae_hash": "f00d"}
    assert pairs(info.tool) == {"modelspec.title": "My LoRA", "modelspec.prediction_type": "flow"}
    assert info.other_keys.total == 0


def test_network_args_parts_and_buckets_follow_the_training_settings() -> None:
    info = read_training_info(
        {
            "ss_network_args": '{"algo": "lokr"}',
            "ss_bucket_info": '{"buckets": {"0": {"resolution": [1024, 1024], "count": 2}}}',
        }
    )
    assert pairs(info.training) == {
        "ss_network_args": '{"algo": "lokr"}',
        "ss_network_args.algo": "lokr",
        "ss_bucket_info": "1 bucket, 2 images (with repeats), 1024x1024",
    }
    assert info.other_keys.total == 0
