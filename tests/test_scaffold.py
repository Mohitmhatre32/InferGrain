"""Smoke test for packaging only; this is not a model correctness test."""

from infergrain import __version__


def test_package_import():
    assert __version__ == "0.0.1"
