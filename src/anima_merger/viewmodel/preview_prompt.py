"""The prompt the Preview page sends to `generate` (no Qt).

The page has an optional template for the prompt and one for the negative, written as
`text {PROMPT} text` like the styles of Krita AI Diffusion: `{PROMPT}` is where the text the user
typed goes, and a template without it takes that text at the end. The trigger words of the LoRAs
in the list go before the prompt (decision of the user, 2026-11-21: with the tag prompts of Anima
the subject usually comes first), each word once. Empty parts leave no double commas. The negative
never gets the trigger words.

The text encoder reads at most `MAX_TEXT_TOKENS` tokens and cuts the rest. The window has no
tokenizer, so the count is an estimate (about 3 characters per token for tag prompts, probabile)
and only gives a warning near the limit.
"""

import math
import re
from collections.abc import Sequence
from typing import Final

from anima_merger.preview.request import MAX_TEXT_TOKENS

PLACEHOLDER: Final = "{PROMPT}"
CHARS_PER_TOKEN: Final = 3  # a cautious guess for tag prompts: it rather counts too many
TOKEN_WARNING_SHARE: Final = 0.85  # warn from this share of the limit
SEPARATOR: Final = ", "
_EMPTY_ITEMS: Final = re.compile(r"(\s*,\s*){2,}")
_EDGES: Final = " ,\t\n"


def joined_triggers(texts: Sequence[str]) -> tuple[str, ...]:
    """The trigger words of the rows (each a comma-separated text), in order, each once (the same
    word in another case counts once)."""
    seen: set[str] = set()
    words: list[str] = []
    for text in texts:
        for word in (part.strip() for part in text.split(",")):
            if word and word.casefold() not in seen:
                seen.add(word.casefold())
                words.append(word)
    return tuple(words)


def _tidy(text: str) -> str:
    """No empty item between commas, and no comma or space at the ends."""
    return _EMPTY_ITEMS.sub(SEPARATOR, text).strip(_EDGES)


def _fill(template: str, body: str) -> str:
    template = template.strip()
    if not template:
        return body
    if PLACEHOLDER in template:
        return _tidy(template.replace(PLACEHOLDER, body))
    return _tidy(f"{template}{SEPARATOR}{body}")


def compose_prompt(template: str, prompt: str, triggers: Sequence[str]) -> str:
    """The prompt as `generate` gets it: the trigger words, then the prompt, in the template."""
    words = joined_triggers(triggers)
    body = prompt.strip()
    # A comma typed before the first word would double the one that follows the trigger words.
    parts = [*words, body.lstrip(_EDGES) if words else body]
    return _fill(template, SEPARATOR.join(part for part in parts if part))


def compose_negative(template: str, negative: str) -> str:
    """The negative prompt as `generate` gets it: the text typed, in its template."""
    return _fill(template, negative.strip())


def estimated_tokens(text: str) -> int:
    """About how many tokens the text encoder reads for `text` (an estimate, probabile)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def near_token_limit(text: str) -> bool:
    """Whether the estimate is close to the limit, past which the text encoder cuts the prompt."""
    return estimated_tokens(text) >= TOKEN_WARNING_SHARE * MAX_TEXT_TOKENS
