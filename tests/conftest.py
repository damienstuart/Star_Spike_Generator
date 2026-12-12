"""Pytest fixtures for the Star Spike Generator tests."""

from __future__ import annotations

import types

import numpy as np
import pytest

from support import (
    SMALL_SCENE,
    FakeSiril,
    SolvedFakeSiril,
    WindowDriver,
    catalog_starfield,
    ssg,
    starfield,
)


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
            information=recorder("information"),
            warning=recorder("warning"),
            critical=recorder("critical"),
        ),
    )
    return shown


@pytest.fixture(autouse=True)
def settings_folder(tmp_path):
    """
    Keep saved settings in a folder of the test's own, so tests start from
    the defaults and never touch the user's settings.
    """
    from PyQt6.QtCore import QSettings

    folder = tmp_path / "settings"
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder)
    )
    return folder


@pytest.fixture
def open_window(qapp, messages, tmp_path):
    """
    Factory that opens a shown SpikeGeneratorWindow on a synthetic star field
    of the given (rows, columns) size and waits for its first preview. Every
    window still open at the end of the test is closed.

    By default the image isn't plate-solved. Pass ``catalog``, a dict of
    SolvedFakeSiril options ({} for the defaults), for a plate-solved star
    field with a local star catalog.
    """
    opened: list[WindowDriver] = []

    def open_(
        scene_size: tuple[int, int] = SMALL_SCENE, catalog: dict | None = None
    ) -> WindowDriver:
        if catalog is None:
            scene = starfield(*scene_size)
            # Siril hands over bottom-up rows.
            siril = FakeSiril(np.ascontiguousarray(np.flipud(scene)))
        else:
            scene, stars = catalog_starfield(*scene_size)
            workdir = tmp_path / f"siril_workdir_{len(opened)}"
            workdir.mkdir()
            siril = SolvedFakeSiril(
                np.ascontiguousarray(np.flipud(scene)), stars, workdir, **catalog
            )
        window = ssg.SpikeGeneratorWindow(siril)
        window.resize(1400, 950)
        window.show()
        window.activateWindow()
        window_driver = WindowDriver(qapp, window, siril, scene)
        window_driver.messages = messages
        opened.append(window_driver)
        assert window_driver.wait_until(
            lambda: window_driver.previews
            and not window_driver.viewer.source_image.isNull()
        ), "first preview never arrived"
        return window_driver

    yield open_
    for window_driver in opened:
        if window_driver.window.isVisible():
            window_driver.window.close()
        window_driver.window.deleteLater()
    qapp.processEvents()


@pytest.fixture
def driver(request, open_window):
    """
    An open window with its first preview rendered. Parametrize indirectly
    with a (rows, columns) scene size; the default is SMALL_SCENE.
    """
    return open_window(getattr(request, "param", SMALL_SCENE))
