"""
Shared test support.

Loads Star_Spike_Generator.py outside Siril with a stub ``sirilpy`` module
(the real one exists only inside Siril), and provides synthetic star fields,
a fake Siril connection, and a driver that operates the window with
simulated mouse and keyboard input.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

# Render offscreen so the tests run without a display. Set before Qt loads.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "Star_Spike_Generator.py"


def load_script() -> types.ModuleType:
    """Import the script with a stub sirilpy that installs nothing."""
    stub = types.ModuleType("sirilpy")
    stub.ensure_installed = lambda *args, **kwargs: None
    stub.SirilInterface = object
    sys.modules["sirilpy"] = stub
    spec = importlib.util.spec_from_file_location("star_spike_generator", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ssg = load_script()

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QImage, QKeyEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402


# Full-resolution scene sizes (rows, columns). The default 2400 px preview
# shows the small scene at full size and the large one at 3/4 size, so tests
# run on both cover the preview-to-full-resolution mapping.
SMALL_SCENE = (900, 1200)
LARGE_SCENE = (2400, 3200)


@functools.lru_cache(maxsize=None)
def _starfield(
    height: int, width: int, n_stars: int, seed: int, channels: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((height, width, channels), 0.08, dtype=np.float32)
    image += rng.normal(0.0, 0.01, image.shape).astype(np.float32)
    for _ in range(n_stars):
        cy, cx = rng.uniform(0, height), rng.uniform(0, width)
        sigma = float(np.clip(rng.lognormal(0.3, 0.7), 0.6, 14.0))
        amplitude = float(rng.uniform(0.15, 3.0))
        tint = rng.uniform(0.6, 1.0, channels).astype(np.float32)
        radius = int(sigma * 5) + 2
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius + 1, height)
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius + 1, width)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        profile = amplitude * np.exp(
            -((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma * sigma)
        )
        image[y0:y1, x0:x1] += profile[..., None] * tint
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    image.setflags(write=False)
    return image


def starfield(
    height: int, width: int, n_stars: int = 500, seed: int = 9, channels: int = 3
) -> np.ndarray:
    """
    Stretched-looking synthetic star field: Gaussian stars of varied size,
    brightness and tint on a faint noisy background, top-down rows, 0..1.
    """
    return _starfield(height, width, n_stars, seed, channels).copy()


class FakeSiril:
    """The parts of sirilpy.SirilInterface the window uses."""

    def __init__(self, data: np.ndarray):
        self.data = data
        self.pushed: np.ndarray | None = None
        self.undo_labels: list[str] = []
        self.logs: list[str] = []

    def image_lock(self):
        return contextlib.nullcontext()

    def get_image(self):
        return types.SimpleNamespace(data=self.data)

    def log(self, message: str) -> None:
        self.logs.append(message)

    def undo_save_state(self, label: str) -> None:
        self.undo_labels.append(label)

    def set_image_pixeldata(self, data: np.ndarray) -> None:
        self.pushed = np.array(data, copy=True)


def qimage_rgb(image: QImage) -> np.ndarray:
    """Copy of a QImage as a rows × columns × 3 uint8 array."""
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    rows = np.frombuffer(bits, np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, : image.width() * 3].reshape(image.height(), image.width(), 3).copy()


def line(start, end, steps: int = 25) -> list[tuple[float, float]]:
    """Points from ``start`` to ``end`` in preview pixels."""
    return [
        (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)
        for t in np.linspace(0.0, 1.0, steps)
    ]


class WindowDriver:
    """Operates a SpikeGeneratorWindow the way a user would."""

    def __init__(self, app: QApplication, window, siril: FakeSiril, scene: np.ndarray):
        self.app = app
        self.window = window
        self.siril = siril
        self.scene = scene  # top-down, as shown in the viewer
        self.previews: dict[int, np.ndarray] = {}
        window.worker.preview_done.connect(self._record_preview)

    def _record_preview(self, job_id: int, result, _selection) -> None:
        self.previews[job_id] = result

    @property
    def viewer(self):
        return self.window.viewer

    @property
    def scale(self) -> float:
        """Preview pixels per full-resolution pixel."""
        return self.window.preview_scale

    # ----- waiting ---------------------------------------------------------------

    def process_events(self) -> None:
        self.app.processEvents()

    def wait_until(self, condition, timeout: float = 60.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            if condition():
                return True
            QTest.qWait(20)
        return False

    def refresh_preview(self) -> np.ndarray:
        """Render the preview for the current settings and return it."""
        self.window.timer.stop()
        self.window.request_preview()
        job_id = self.window._preview_job_id
        assert self.wait_until(lambda: job_id in self.previews), "preview never arrived"
        return self.previews[job_id]

    def activate(self) -> None:
        self.window.activateWindow()
        assert self.wait_until(self.window.isActiveWindow, 5.0), "window never became active"

    # ----- settings ----------------------------------------------------------------

    def enable_mask(self) -> None:
        self.window.mask_enabled_checkbox.setChecked(True)
        self.process_events()

    def select_combo_data(self, combo, data) -> None:
        combo.setCurrentIndex(combo.findData(data))
        self.process_events()

    def mask_state(self):
        return self.window.mask_strokes, len(self.window._mask_history)

    # ----- mouse -------------------------------------------------------------------

    def viewport_pos(self, px: float, py: float) -> QPoint:
        """Viewport position of a preview-pixel coordinate, in whole pixels."""
        position = self.viewer.view_point(QPointF(px, py))
        return QPoint(int(round(position.x())), int(round(position.y())))

    def near_center(self, dx: int = 0, dy: int = 0) -> QPoint:
        return self.viewer.viewport().rect().center() + QPoint(dx, dy)

    def drag(self, points, modifier=Qt.KeyboardModifier.NoModifier) -> None:
        """Left-drag through ``points`` given in preview pixels."""
        viewport = self.viewer.viewport()
        left = Qt.MouseButton.LeftButton
        QTest.mousePress(viewport, left, modifier, self.viewport_pos(*points[0]))
        for point in points[1:]:
            QTest.mouseMove(viewport, self.viewport_pos(*point))
            self.app.processEvents()
        QTest.mouseRelease(viewport, left, modifier, self.viewport_pos(*points[-1]))
        self.app.processEvents()

    def click(self, pos: QPoint) -> None:
        QTest.mouseClick(
            self.viewer.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            pos,
        )
        self.app.processEvents()

    def double_click(self, pos: QPoint, second_press: bool = False) -> None:
        """
        The widget event sequence of a real double-click: press, release,
        double-click, release. Some platforms also send a second press just
        before the double-click event.
        """
        viewport = self.viewer.viewport()
        left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        QTest.mousePress(viewport, left, none, pos)
        QTest.mouseRelease(viewport, left, none, pos)
        if second_press:
            QTest.mousePress(viewport, left, none, pos)
        QTest.mouseDClick(viewport, left, none, pos)
        QTest.mouseRelease(viewport, left, none, pos)
        self.app.processEvents()

    def zoom_in(self, zoom: float = 3.0) -> None:
        """Zoom about the middle of the view."""
        self.viewer.set_zoom(zoom)
        self.app.processEvents()

    def center_on(self, fx: float, fy: float) -> None:
        """Pan so the given fraction of the image is in the middle of the view."""
        viewer = self.viewer
        image = viewer.source_image
        middle = viewer.viewport().rect()
        viewer.offset = QPointF(
            middle.width() / 2.0 - fx * image.width() * viewer.zoom,
            middle.height() / 2.0 - fy * image.height() * viewer.zoom,
        )
        viewer.viewport().update()
        self.app.processEvents()

    def is_fitted(self) -> bool:
        viewport = self.viewer.viewport()
        image = self.viewer.source_image
        expected = min(viewport.width() / image.width(), viewport.height() / image.height())
        return self.viewer.fit_mode and abs(self.viewer.zoom - expected) < 1e-9

    # ----- keyboard ----------------------------------------------------------------

    def key(self, key, modifier=Qt.KeyboardModifier.NoModifier) -> None:
        QTest.keyClick(self.window, key, modifier)
        self.app.processEvents()

    def space(self, widget, event_type: QEvent.Type, autorepeat: bool = False) -> None:
        """Deliver a Space press or release to ``widget``."""
        event = QKeyEvent(
            event_type, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", autorepeat
        )
        QApplication.sendEvent(widget, event)
        self.app.processEvents()

    # ----- viewer state --------------------------------------------------------------

    def shows(self, image) -> bool:
        return self.viewer.source_image.cacheKey() == image.cacheKey()

    def wait_for_processed_view(self) -> None:
        window = self.window
        assert self.wait_until(
            lambda: window._processed_image is not None
            and self.shows(window._processed_image)
        ), "processed preview never shown"
