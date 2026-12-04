"""Answers shaped like those of the Civitai API (checked on 2026-12-04 with a public LoRA)."""

from typing import Any

SHA = "df7c757437ef3696e76ee5cc18c063681478639132547b6292b0b4d773814ba5"
OTHER_SHA = "0" * 64
MODEL_ID = 264290
VERSION_ID = 1558543


def version_answer(sha: str = SHA, **changes: Any) -> dict[str, Any]:
    """`/api/v1/model-versions/by-hash/<sha>`, without the parts the app does not read."""
    answer: dict[str, Any] = {
        "id": VERSION_ID,
        "modelId": MODEL_ID,
        "name": "Abstract Painting",
        "baseModel": "Anima",
        "trainedWords": ["abstractionism, brush stroke, traditional media, "],
        "description": "<p>untrusted <script>html</script></p>",
        "downloadUrl": "https://elsewhere.example/file",
        "model": {"name": "Not Artists Styles", "type": "LORA", "nsfw": False, "poi": False},
        "files": [
            {
                "name": "Abstract Painting.safetensors",
                "type": "Model",
                "hashes": {"AutoV2": sha[:10].upper(), "SHA256": sha.upper()},
            }
        ],
        "images": [{"url": "https://image.civitai.com/x.jpeg"}],
    }
    answer.update(changes)
    return answer


def model_answer(**changes: Any) -> dict[str, Any]:
    """`/api/v1/models/<id>`, without the parts the app does not read."""
    answer: dict[str, Any] = {
        "id": MODEL_ID,
        "name": "Not Artists Styles",
        "type": "LORA",
        "nsfw": False,
        "creator": {"username": "obuyb404", "image": "https://image.civitai.com/a.jpeg"},
        "tags": ["anime", "style"],
    }
    answer.update(changes)
    return answer
