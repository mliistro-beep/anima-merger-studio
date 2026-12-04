"""network_args_settings: the parts of ss_network_args that tell the kind of network (untrusted)."""

import json

import pytest

from anima_merger.core.lora_network_args import NETWORK_ARGS_KEY, network_args_settings
from anima_merger.core.lora_setting import Setting


def test_json_args_give_one_setting_per_known_part() -> None:
    raw = json.dumps({"algo": "lokr", "conv_dim": "8", "conv_alpha": 4, "dora_wd": "True"})
    assert network_args_settings({NETWORK_ARGS_KEY: raw}) == (
        Setting("ss_network_args.algo", "lokr"),
        Setting("ss_network_args.conv_dim", "8"),
        Setting("ss_network_args.conv_alpha", "4"),
        Setting("ss_network_args.dora_wd", "True"),
    )


def test_python_style_args_are_read_too() -> None:
    raw = "{'algo': 'locon', 'conv_dim': 4, 'dora_wd': True, 'train_norm': False}"
    assert network_args_settings({NETWORK_ARGS_KEY: raw}) == (
        Setting("ss_network_args.algo", "locon"),
        Setting("ss_network_args.conv_dim", "4"),
        Setting("ss_network_args.dora_wd", "True"),
    )


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not a dict",
        "[1, 2]",
        "{'algo': ",
        '{"verbose": "True", "dropout": null}',
        "__import__('os').system('true')",
        "{" + "'a': 1, " * 5000 + "}",
        "[" * 4000,  # deeper than Python can parse
        "[" * 2000 + "]" * 2000,
    ],
)
def test_args_without_known_parts_or_unreadable_give_nothing(raw: str) -> None:
    assert network_args_settings({NETWORK_ARGS_KEY: raw}) == ()


def test_no_key_gives_nothing() -> None:
    assert network_args_settings({}) == ()


def test_a_value_that_is_not_plain_text_is_not_readable() -> None:
    raw = json.dumps({"algo": "lo‮kr", "conv_dim": [1, 2], "conv_alpha": 1.5})
    assert network_args_settings({NETWORK_ARGS_KEY: raw}) == (
        Setting("ss_network_args.algo", None),
        Setting("ss_network_args.conv_dim", None),
        Setting("ss_network_args.conv_alpha", "1.5"),
    )
