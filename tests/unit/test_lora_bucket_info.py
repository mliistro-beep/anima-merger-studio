"""bucket_setting: ss_bucket_info summed up in one line (untrusted JSON)."""

import json

import pytest

from anima_merger.core.lora_bucket_info import BUCKET_KEY, MAX_BUCKET_CHARS, bucket_setting
from anima_merger.core.lora_setting import Setting


def _info(*buckets: tuple[int, int, int]) -> str:
    return json.dumps(
        {
            "buckets": {
                str(n): {"resolution": [w, h], "count": c} for n, (w, h, c) in enumerate(buckets)
            },
            "mean_img_ar_error": 0.01,
        }
    )


def test_the_buckets_are_summed_up() -> None:
    raw = _info((320, 1024, 14), (1024, 1024, 100), (1024, 704, 6))
    assert bucket_setting({BUCKET_KEY: raw}) == Setting(
        BUCKET_KEY, "3 buckets, 120 images (with repeats), 320x1024 to 1024x1024"
    )


def test_one_bucket_is_named_alone() -> None:
    assert bucket_setting({BUCKET_KEY: _info((1024, 1024, 1))}) == Setting(
        BUCKET_KEY, "1 bucket, 1 image (with repeats), 1024x1024"
    )


def test_no_key_gives_none() -> None:
    assert bucket_setting({}) is None


@pytest.mark.parametrize(
    "raw",
    [
        "nope",
        "[]",
        json.dumps({"buckets": []}),
        json.dumps({"buckets": {}}),
        json.dumps({"buckets": {"0": {"resolution": [1024], "count": 1}}}),
        json.dumps({"buckets": {"0": {"resolution": [1024, -5], "count": 1}}}),
        json.dumps({"buckets": {"0": {"resolution": [1024, 1024], "count": "1"}}}),
        json.dumps({"buckets": {"0": {"resolution": [1024, 1024], "count": True}}}),
        json.dumps({"buckets": {"0": {"resolution": [10**9, 1024], "count": 1}}}),
        json.dumps({"buckets": {"0": "x"}}),
        "x" * (MAX_BUCKET_CHARS + 1),
        "[" * 200_000,  # deeper than Python can parse
        '{"buckets": ' + "[" * 100_000 + "]" * 100_000 + "}",
    ],
)
def test_unreadable_bucket_info_is_not_readable(raw: str) -> None:
    assert bucket_setting({BUCKET_KEY: raw}) == Setting(BUCKET_KEY, None)
