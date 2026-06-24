"""Smoke test for the package scaffold: it imports and exposes a version."""

import camera_trap_id


def test_version_is_nonempty_string():
    assert isinstance(camera_trap_id.__version__, str)
    assert camera_trap_id.__version__ != ""
