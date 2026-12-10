"""Pytest fixtures for the Star Spike Generator tests."""

from __future__ import annotations

import types

import numpy as np
import pytest

from support import SMALL_SCENE, FakeSiril, WindowDriver, ssg, starfield


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def messages(monkeypatch) -> list[tuple[str, str]]:
    """Message boxes the window shows, recorded instead of displayed."""
    shown: list[tuple[str, str]] = []

    def recorder(kind):
        def show(parent, title, text, *args, **kwargs):
            shown.append((kind, text))

        return show

    monkeypatch.setattr(
        ssg,
        "QMessageBox",
        types.SimpleNamespace(
            information=recorder("information"), critical=recorder("critical")
        ),
    )
    return shown


@pytest.fixture
def driver(request, qapp, messages):
    """
    A shown SpikeGeneratorWindow on a synthetic star field, with its first
    preview rendered. Parametrize indirectly with a (rows, columns) scene
    size; the default is SMALL_SCENE.
    """
    height, width = getattr(request, "param", SMALL_SCENE)
    scene = starfield(height, width)
    # Siril hands over bottom-up rows.
    siril = FakeSiril(np.ascontiguousarray(np.flipud(scene)))
    window = ssg.SpikeGeneratorWindow(siril)
    window.resize(1400, 950)
    window.show()
    window.activateWindow()
    window_driver = WindowDriver(qapp, window, siril, scene)
    window_driver.messages = messages
    assert window_driver.wait_until(
        lambda: window_driver.previews and not window_driver.viewer.source_image.isNull()
    ), "first preview never arrived"
    yield window_driver
    window.close()
    window.deleteLater()
    qapp.processEvents()
