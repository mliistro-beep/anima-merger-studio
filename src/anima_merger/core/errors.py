"""The common base of the expected failures of the app."""


class AnimaMergerError(ValueError):
    """The base of every expected failure of the app.

    The message says what is wrong and what to do, so a caller can show it as it is. It stays a
    ValueError so the code that already catches ValueError keeps working.
    """
