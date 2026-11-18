"""Typed errors of the interface texts. Each message says what is wrong and what to do."""

from anima_merger.core.errors import AnimaMergerError


class I18nError(AnimaMergerError):
    """Base of the errors raised when the language is set or a catalogue is read."""


class UnknownLanguage(I18nError):
    """A language the app has no interface texts for."""


class MalformedCatalogue(I18nError):
    """A catalogue file that cannot be read or does not follow the format."""
