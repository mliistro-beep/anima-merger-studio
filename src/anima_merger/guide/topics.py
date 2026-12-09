"""The topics of the guide: files of cards that belong to no command (decided in M4.10a).

A card key starts with a command (`merge.out`) or with one of these topics. A topic holds only
limit, warning and error cards, never an option card:

- `anima`: what every page assumes about Anima files (generations, blocks, kept keys);
- `app`: the window itself (queue, settings, language, the "?" button, Simple and Advanced);
- `checks`: one card per finding of the safety checks (`core.safety_types.Code`);
- `errors`: one card per group of errors the app can stop with.
"""

ANIMA = "anima"
APP = "app"
CHECKS = "checks"
ERRORS = "errors"
TOPICS = frozenset({ANIMA, APP, CHECKS, ERRORS})
