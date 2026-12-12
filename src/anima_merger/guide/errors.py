"""Typed errors of the explanation texts. Each message says what is wrong and what to do."""

from anima_merger.core.errors import AnimaMergerError


class GuideError(AnimaMergerError):
    """Base of the errors raised when explanation texts are asked for or read."""


class UnknownGuideLanguage(GuideError):
    """A language that the app has no explanation texts for."""


class UnknownGuideKey(GuideError):
    """A key that no explanation card has."""


class MalformedGuideFile(GuideError):
    """A text file of the guide that cannot be read or does not follow the schema."""
