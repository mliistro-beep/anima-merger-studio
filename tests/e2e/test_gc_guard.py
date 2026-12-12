"""The window collects Python garbage on the main thread only (ui/gc_guard.py).

A cycle holding Qt objects collected by the automatic GC inside a reader thread makes Shiboken
defer the deletion to the main thread after Qt may have freed the objects (crash seen in M4.3b).
"""

import gc
import weakref

import pytest
from pytestqt.qtbot import QtBot

from anima_merger.ui.gc_guard import install_main_thread_gc

pytestmark = pytest.mark.e2e


class _Node:
    def __init__(self) -> None:
        self.me = self


def test_the_automatic_gc_is_off_while_the_guard_runs_and_back_after(qtbot: QtBot) -> None:
    assert gc.isenabled()
    guard = install_main_thread_gc(interval_ms=20)
    try:
        assert not gc.isenabled()
    finally:
        guard.stop()
    assert gc.isenabled()


def test_the_guard_collects_cycles_on_the_main_thread(qtbot: QtBot) -> None:
    guard = install_main_thread_gc(interval_ms=20)
    try:
        node = _Node()
        ref = weakref.ref(node)
        del node
        # No allocations needed: the young generation is collected on every tick.
        qtbot.waitUntil(lambda: ref() is None, timeout=2000)
    finally:
        guard.stop()


def test_stopping_twice_is_harmless(qtbot: QtBot) -> None:
    guard = install_main_thread_gc(interval_ms=20)
    guard.stop()
    guard.stop()
    assert gc.isenabled()
