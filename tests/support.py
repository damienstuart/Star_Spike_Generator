"""
Shared test support.

Loads Star_Spike_Generator.py outside Siril with a stub ``sirilpy`` module
(the real one exists only inside Siril), and provides synthetic star fields,
fake Siril connections (with and without a plate solution and star
catalog), and a driver that operates the window with simulated mouse and
keyboard input.
"""

from __future__ import annotations

import contextlib
import functools
import gzip
import importlib.util
import math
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


@functools.lru_cache(maxsize=None)
def _catalog_starfield(
    height: int, width: int, n_stars: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.full((height, width, 3), 0.06, dtype=np.float32)
    image += rng.normal(0.0, 0.008, image.shape).astype(np.float32)
    # Red nebulosity over the left half, and a galaxy on the right. Neither
    # is in the catalog.
    nebula = 0.35 * np.exp(
        -(((yy - 0.5 * height) / (0.35 * height)) ** 2)
        - ((xx - 0.3 * width) / (0.25 * width)) ** 2
    )
    image += nebula[..., None] * np.array([1.0, 0.35, 0.45], np.float32)
    galaxy_row, galaxy_column = GALAXY_CENTER[0] * height, GALAXY_CENTER[1] * width
    galaxy_distance = (yy - galaxy_row) ** 2 + (xx - galaxy_column) ** 2
    galaxy = 0.6 * np.exp(-galaxy_distance / (2 * 25.0**2)) + 0.5 * np.exp(
        -galaxy_distance / (2 * 5.0**2)
    )
    image += galaxy[..., None] * np.array([1.0, 0.9, 0.75], np.float32)

    # Stars: brighter stars are larger, as in a stretched image. Each row of
    # ``stars`` is (row, column, magnitude).
    magnitudes = np.clip(13.5 - rng.exponential(1.6, n_stars), 4.0, 13.5)
    rows = rng.uniform(3.0, height - 3.0, n_stars)
    columns = rng.uniform(3.0, width - 3.0, n_stars)
    keep = (rows - galaxy_row) ** 2 + (columns - galaxy_column) ** 2 > 80.0**2
    stars = np.column_stack([rows, columns, magnitudes])[keep]
    for row, column, magnitude in stars:
        sigma = float(np.clip(0.8 + 0.45 * (13.0 - magnitude), 0.8, 6.0))
        amplitude = 0.2 + 0.16 * (13.0 - magnitude)
        tint = rng.uniform(0.7, 1.0, 3).astype(np.float32)
        radius = int(sigma * 5) + 2
        y0, y1 = max(int(row) - radius, 0), min(int(row) + radius + 1, height)
        x0, x1 = max(int(column) - radius, 0), min(int(column) + radius + 1, width)
        sy, sx = np.mgrid[y0:y1, x0:x1]
        profile = amplitude * np.exp(
            -((sy - row) ** 2 + (sx - column) ** 2) / (2 * sigma * sigma)
        )
        image[y0:y1, x0:x1] += profile[..., None] * tint
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    image.setflags(write=False)
    stars.setflags(write=False)
    return image, stars


# Galaxy center in catalog star fields, as fractions of (rows, columns).
GALAXY_CENTER = (0.7, 0.75)


def catalog_starfield(
    height: int, width: int, n_stars: int = 700, seed: int = 21
) -> tuple[np.ndarray, np.ndarray]:
    """
    A stretched-looking RGB star field with nebulosity and a galaxy, top-down
    rows, 0..1, and its star catalog: one (row, column, magnitude) per star,
    at the exact center of the star in the image.
    """
    image, stars = _catalog_starfield(height, width, n_stars, seed)
    return image.copy(), stars.copy()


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


class SolvedFakeSiril(FakeSiril):
    """
    A fake Siril whose image is plate-solved, with a local star catalog.

    ``stars`` holds (row, column, magnitude) in top-down image pixels. The
    plate solution is a plain linear one; radec2pix reports x and y from the
    image's top-left corner with pixel centers at .5, as Siril does for an
    image stored bottom-up. With ``flipped`` it reports y from the bottom
    instead. Stars just outside the image are added to the catalog.

    conesearch run directly draws markers and switches the annotation
    display on; run from an "@script.ssf" command script it does neither.
    "show -clear" removes the markers. Options make command scripts, the
    local catalog or "show" fail.

    With ``solved`` False the image starts without a plate solution. As in
    Siril, get_image_fits_header returns the cards one per line without an
    END card, followed by the C string terminator, and a header sent with
    set_image_metadata_from_header_string is read only up to its first NUL.
    That header gives the image a plate solution when it has CTYPE1, centered
    on its CRVAL1 and CRVAL2, and removes it otherwise. ``header_rejected``
    makes Siril refuse headers and ``header_ignored`` makes it take them
    without loading a plate solution.
    """

    RA_CENTER, DEC_CENTER = 150.0, 20.0
    DEGREES_PER_PIXEL = 1.2 / 3600.0

    def __init__(
        self,
        data: np.ndarray,
        stars: np.ndarray,
        workdir,
        script_mode: bool = True,
        catalog_installed: bool = True,
        flipped: bool = False,
        show_fails: bool = False,
        solved: bool = True,
        header_rejected: bool = False,
        header_ignored: bool = False,
    ):
        super().__init__(data)
        self.height, self.width = data.shape[:2]
        outside = np.array(
            [[-40.0, 100.0, 6.0], [100.0, self.width + 30.0, 7.0]], dtype=np.float64
        )
        self.stars = np.vstack([stars, outside])
        self.workdir = str(workdir)
        self.script_mode = script_mode
        self.catalog_installed = catalog_installed
        self.flipped = flipped
        self.show_fails = show_fails
        self.commands: list[tuple[str, ...]] = []
        self.markers_shown = False
        self.annotations_on = False
        self.solved = solved
        self.ra_center, self.dec_center = self.RA_CENTER, self.DEC_CENTER
        self.header_rejected = header_rejected
        self.header_ignored = header_ignored
        self.header_cards = image_header_cards(
            self.width, self.height, extra=[fits_card("EXPTIME", 60.0)]
        )
        self.header_sets: list[str] = []

    def get_image_fits_header(self) -> str:
        return "".join(card.rstrip() + "\n" for card in self.header_cards) + "\x00"

    def set_image_metadata_from_header_string(self, header: str) -> bool:
        self.header_sets.append(header)
        if self.header_rejected:
            raise RuntimeError("Siril refused the header")
        # Siril reads the header as a C string.
        header = header.split("\x00", 1)[0]
        lines = [line for line in header.split("\n") if line.strip()]
        assert all(len(line) <= 80 for line in lines)
        self.header_cards = [
            line.ljust(80) for line in lines if line.rstrip() != "END"
        ]
        if self.header_ignored:
            return True
        values = ssg.header_values(self.header_cards)
        self.solved = "CTYPE1" in values
        if self.solved:
            self.ra_center = float(values["CRVAL1"])
            self.dec_center = float(values["CRVAL2"])
        return True

    def _require_solution(self) -> None:
        if not self.solved:
            raise RuntimeError("The image isn't plate-solved")

    def get_siril_wd(self) -> str:
        return self.workdir

    def pix2radec(self, x: float, y: float) -> tuple[float, float]:
        self._require_solution()
        return (
            self.ra_center + (x - self.width / 2.0) * self.DEGREES_PER_PIXEL,
            self.dec_center - (y - self.height / 2.0) * self.DEGREES_PER_PIXEL,
        )

    def radec2pix(self, ra: float, dec: float) -> tuple[float, float]:
        self._require_solution()
        x = (ra - self.ra_center) / self.DEGREES_PER_PIXEL + self.width / 2.0
        y = (self.dec_center - dec) / self.DEGREES_PER_PIXEL + self.height / 2.0
        return x, (self.height - y if self.flipped else y)

    def cmd(self, *args: str) -> None:
        self.commands.append(args)
        if args[0].startswith("@"):
            if not self.script_mode:
                raise RuntimeError("Command '@' failed")
            with open(args[0][1:], encoding="utf-8") as handle:
                lines = [line.split() for line in handle if line.strip()]
            assert lines[0][0] == "requires"
            for words in lines[1:]:
                if words[0] == "conesearch":
                    # A failing command ends the script; the caller only
                    # sees that no results file appears.
                    with contextlib.suppress(RuntimeError):
                        self._conesearch(words, display=False)
            return
        if args[0] == "show":
            if self.show_fails:
                raise RuntimeError("Command 'show' failed")
            if args[1:] == ("-clear",):
                self.markers_shown = False
            return
        if args[0] == "conesearch":
            self._conesearch(args, display=True)

    def _conesearch(self, args, display: bool) -> None:
        self._require_solution()
        if not self.catalog_installed:
            raise RuntimeError("Command 'conesearch' failed: no local catalog")
        depth = float(args[1])
        out = next(arg[len("-out="):] for arg in args if arg.startswith("-out="))
        path = out if os.path.isabs(out) else os.path.join(self.workdir, out)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("ra,dec,pmra,pmdec,mag,teff,source_id\n")
            for row, column, magnitude in self.stars:
                if magnitude <= depth:
                    # The catalog holds the true sky positions, whatever
                    # plate solution the image has.
                    ra = self.RA_CENTER + (column + 0.5 - self.width / 2.0) * self.DEGREES_PER_PIXEL
                    dec = self.DEC_CENTER - (row + 0.5 - self.height / 2.0) * self.DEGREES_PER_PIXEL
                    handle.write(f"{ra:.9f},{dec:.9f},1.5,-2.0,{magnitude:.4f},5600,\n")
        if display:
            self.markers_shown = True
            self.annotations_on = True


FITS_END = "END".ljust(80)


def fits_card(keyword: str, value=None, comment: str = "") -> str:
    """An 80-character FITS header card; a keyword alone without ``value``."""
    if value is None:
        return keyword.ljust(80)
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        text = ("'" + value.replace("'", "''").ljust(8) + "'").ljust(20)
    else:
        text = repr(value).rjust(20)
    card = f"{keyword:<8}= {text}"
    if comment:
        card += f" / {comment}"
    return card.ljust(80)[:80]


def image_header_cards(
    width: int, height: int, top_down: bool = False, extra=()
) -> list[str]:
    """Header cards of a FITS file holding a width × height RGB image."""
    cards = [
        fits_card("SIMPLE", True),
        fits_card("BITPIX", -32),
        fits_card("NAXIS", 3),
        fits_card("NAXIS1", width),
        fits_card("NAXIS2", height),
        fits_card("NAXIS3", 3),
    ]
    if top_down:
        cards.append(fits_card("ROWORDER", "TOP-DOWN"))
    return cards + list(extra)


def plate_solution_cards(ra: float = 150.0, dec: float = 20.0) -> list[str]:
    """The header cards of a plate solution centered on ``ra``, ``dec``."""
    scale = SolvedFakeSiril.DEGREES_PER_PIXEL
    return [
        fits_card("OBJCTRA", "10 00 00.000"),
        fits_card("OBJCTDEC", "+20 00 00.000"),
        fits_card("RA", ra),
        fits_card("DEC", dec),
        fits_card("CTYPE1", "RA---TAN-SIP"),
        fits_card("CTYPE2", "DEC--TAN-SIP"),
        fits_card("CUNIT1", "deg"),
        fits_card("CUNIT2", "deg"),
        fits_card("EQUINOX", 2000.0),
        fits_card("CRPIX1", 600.5),
        fits_card("CRPIX2", 450.5),
        fits_card("CRVAL1", ra),
        fits_card("CRVAL2", dec),
        fits_card("CDELT1", -scale),
        fits_card("CDELT2", scale),
        fits_card("PC1_1", 1.0),
        fits_card("PC1_2", 0.0),
        fits_card("PC2_1", 0.0),
        fits_card("PC2_2", 1.0),
        fits_card("A_ORDER", 2),
        fits_card("A_2_0", 1.5e-8),
        fits_card("B_ORDER", 2),
        fits_card("B_0_2", -2.5e-8),
        fits_card("PLTSOLVD", True, "Siril internal solve"),
    ]


def write_fits_file(path, *headers: list[str], compress: bool = False) -> str:
    """
    Write FITS headers, each padded to whole 2880-byte blocks, followed by a
    block of zero data. Gzip-compressed with ``compress``.
    """
    content = b""
    for cards in headers:
        text = "".join(cards) + FITS_END
        text += " " * (-len(text) % 2880)
        content += text.encode("ascii")
    content += bytes(2880)
    opener = gzip.open if compress else open
    with opener(path, "wb") as handle:
        handle.write(content)
    return str(path)


def flux_magnitude(*magnitudes: float) -> float:
    """Magnitude of the combined light of several stars."""
    return -2.5 * math.log10(sum(10.0 ** (-0.4 * m) for m in magnitudes))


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

    def choose_combo_data(self, combo, data) -> None:
        """Pick a combo box item as a user does, which also emits activated."""
        index = combo.findData(data)
        combo.setCurrentIndex(index)
        combo.activated.emit(index)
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
