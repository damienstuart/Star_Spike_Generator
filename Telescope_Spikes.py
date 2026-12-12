#!/usr/bin/env python3
"""
Telescope Spikes for Siril 1.4.x
====================================

Adds diffraction spikes to the stars of a stretched image, with a live
preview, and pushes the result straight back to Siril. On plate-solved images
stars are chosen from Siril's star catalog, so full images with nebulae and
galaxies get spikes only on stars; stars-only images can instead have their
stars detected in the image.

Features:
  * Spike patterns: 4, 6 or 8 spikes, or the JWST and Roman space-telescope
    patterns (the 4-spike cross is Hubble's), with a separate length for
    secondary spikes. Spikes are equally bright at every angle and meet at the
    star no brighter than a single spike.
  * Optional diffraction fringes: beaded spikes whose beads separate into
    color bands away from the star.
  * Catalog brightness: every catalog star at least as bright as the magnitude
    limit gets full spikes, and slightly fainter stars fade in. Spike length
    follows catalog brightness. Stars the image can't separate get one set of
    spikes.
  * Size in image: stars are detected once on the full-resolution image.
    Every star at least the minimum diameter gets full spikes, smaller stars
    within the cutoff feather fade in, and spike length follows star size.
  * Spike color and brightness follow each star's own color and brightness,
    measured against its local background. Every preview resolution selects
    the same stars, with the same spike brightness, as the result sent to
    Siril.
  * Optional mask painted with a lasso or a resizable brush (add or erase),
    in exclude or include mode, with undo.
  * Preview with wheel zoom, panning and double-click to fit. Changing the
    preview resolution keeps the zoomed view. Hold Space to compare with the
    original image.
  * Save settings stores the current settings, and the window opens with
    them next time. Reset to defaults and Reset to saved return to the
    defaults or to the saved settings.
  * Pixels the spikes do not touch are returned to Siril bit-identical.

Install: put this file in a folder listed under Preferences -> Scripts in Siril,
refresh the scripts list, then run it from the Scripts menu.

Version:  1.2.0
Author:   Damien Stuart
License:  GPL-3.0-or-later
Requires: Siril >= 1.4.0 with sirilpy (scipy and PyQt6 are installed on first run).
          Catalog brightness also needs a plate-solved image and Siril's local
          Gaia catalog.

Credits: based on Aster (Star Cosmetic Enhancement) by Panagiotis Stefos,
GPL-3.0-or-later. Star detection and measurement, the spike shape and the
overall application structure come from Aster.

Copyright (C) 2026 Damien Stuart
Portions copyright (C) Panagiotis Stefos

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License (LICENSE) for details.
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import os
import re
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import zlib
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import sirilpy as s

s.ensure_installed("scipy", "PyQt6")

from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.special import ndtr
from PyQt6.QtCore import (
    QEvent,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPalette,
    QPen,
    QPolygonF,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)


APP_TITLE = "Telescope Spikes"
APP_VERSION = "1.2.0"
APP_AUTHOR = "Damien Stuart"
PREVIEW_MAX = 2400
# Preview resolutions offered, as (label, longest side in pixels); 0 means
# full resolution.
PREVIEW_RESOLUTIONS = (
    ("Preview: 1200 px", 1200),
    ("Preview: 1600 px", 1600),
    ("Preview: 2400 px", 2400),
    ("Preview: 3200 px", 3200),
    ("Preview: Full resolution", 0),
)
# Spike patterns offered, as (key, label). spike_pattern_arms gives each
# pattern's arms.
SPIKE_PATTERNS = (
    ("4", "4 spikes (Hubble)"),
    ("6", "6 spikes"),
    ("8", "8 spikes"),
    ("jwst", "JWST (6 + 2)"),
    ("roman", "Roman (12)"),
)
# Patterns with arms drawn at the secondary length.
SECONDARY_LENGTH_PATTERNS = ("6", "8", "jwst")
# Roman's spikes come in pairs this many degrees either side of every
# multiple of 60°.
ROMAN_PAIR_HALF_ANGLE = 12.5
# Wavelengths of the red, green and blue channels relative to green
# (650, 550 and 450 nm). Diffraction fringes scale with wavelength.
FRINGE_WAVELENGTH_RATIOS = (650.0 / 550.0, 1.0, 450.0 / 550.0)
# Anti-aliasing blur of fringe beads, in working pixels.
FRINGE_ANTIALIAS_SIGMA = 0.5
MASK_MODES = ("exclude", "include")
# How stars are chosen: by catalog magnitude on plate-solved images, or by
# size measured in the image.
STAR_SOURCES = ("catalog", "image")
# Ranges of the Magnitude limit and Fade range controls. The catalog is
# searched down to the faintest magnitude they can select.
MAGNITUDE_LIMIT_RANGE = (3.0, 13.0)
MAGNITUDE_FADE_RANGE = (0.0, 2.0)
CATALOG_DEPTH = MAGNITUDE_LIMIT_RANGE[1] + MAGNITUDE_FADE_RANGE[1]
BRUSH_SIZE_STEP = 1.25  # factor applied by the [ and ] shortcuts

# Control values on first run and for Reset to defaults. The keys are also
# the names the last-used settings are saved under. Sizes are in
# full-resolution pixels; the secondary length and fringes are percentages.
DEFAULT_SETTINGS = {
    "star_source": "catalog",
    "magnitude_limit": 10.0,
    "magnitude_fade": 0.5,
    "length_follows_brightness": 40.0,
    "min_diameter": 100.0,
    "feather": 40.0,
    "highlight": False,
    "spike_pattern": "4",
    "angle": 0.0,
    "length": 400.0,
    "alternate_length": 60.0,
    "width": 3.0,
    "strength": 0.75,
    "fringes": 0.0,
    "fringe_spacing": 40.0,
    "preview_resolution": PREVIEW_MAX,
    "mask_mode": "exclude",
    "brush_size": 120.0,
    "show_mask_overlay": False,
}
# The last-used settings are saved in an INI file in the user's configuration
# folder: ~/.config/TelescopeSpikes/settings.ini on macOS and Linux,
# %APPDATA%\TelescopeSpikes\settings.ini on Windows.
SETTINGS_ORGANIZATION = "TelescopeSpikes"
# Folder of settings saved under the script's previous name, Star Spike
# Generator. They are copied into the settings file when it doesn't exist.
PREVIOUS_SETTINGS_ORGANIZATION = "StarSpikeGenerator"
SETTINGS_APPLICATION = "settings"


@dataclass
class ImageScale:
    black: float
    white: float
    original_dtype: np.dtype
    input_clipped: bool = False


def canonical_hwc(data: np.ndarray) -> tuple[np.ndarray, str]:
    """Return image in H×W×C form and remember the original layout."""
    arr = np.asarray(data)

    if arr.ndim == 2:
        return arr[..., None], "HW"

    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    # Siril normally exposes H×W×C. This fallback also accepts C×H×W.
    if arr.shape[-1] in (1, 3, 4):
        return arr, "HWC"
    if arr.shape[0] in (1, 3, 4):
        return np.moveaxis(arr, 0, -1), "CHW"

    raise ValueError(f"Cannot determine channel axis for image shape: {arr.shape}")


def restore_layout(data_hwc: np.ndarray, layout: str) -> np.ndarray:
    if layout == "HW":
        return data_hwc[..., 0]
    if layout == "CHW":
        return np.moveaxis(data_hwc, -1, 0)
    return data_hwc


def normalize_image(data_hwc: np.ndarray) -> tuple[np.ndarray, ImageScale]:
    """
    Convert linearly to float32 in Siril's 0..1 working range.

    No histogram stretch, percentile rescaling, gamma, or automatic black-point
    adjustment is applied. Float images are expected to use Siril's normal 0..1
    pixel range; 16-bit integer images are divided by their dtype maximum.

    Float values outside 0..1 are clipped for processing only — the final
    result is composited as a delta onto the original data, so out-of-range
    pixels the effect does not touch are preserved exactly.
    """
    arr = data_hwc.astype(np.float32, copy=False)
    dtype = data_hwc.dtype

    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("The loaded image contains no finite pixels.")

    input_clipped = False
    if np.issubdtype(dtype, np.integer):
        black = 0.0
        white = float(np.iinfo(dtype).max)
    else:
        black = 0.0
        white = 1.0
        finite_values = arr[finite]
        input_clipped = bool(
            float(finite_values.min()) < 0.0 or float(finite_values.max()) > 1.0
        )

    norm = np.nan_to_num((arr - black) / (white - black), nan=0.0, posinf=1.0, neginf=0.0)
    norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32), ImageScale(black, white, dtype, input_clipped)


def apply_effect_delta(
    raw_hwc: np.ndarray,
    base_norm: np.ndarray,
    result_norm: np.ndarray,
    scale: ImageScale,
) -> np.ndarray:
    """
    Composite the effect onto the original data as an additive delta.

    The screen blend only brightens, so ``result - base`` is non-negative and
    pixels the effect did not touch get a delta of exactly zero — they are
    returned bit-identical to the input, including float values outside 0..1.
    """
    delta = np.clip(result_norm - base_norm, 0.0, 1.0) * (scale.white - scale.black)
    out = raw_hwc + delta
    if np.issubdtype(scale.original_dtype, np.integer):
        info = np.iinfo(scale.original_dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    else:
        # Cap effect additions at the nominal white point without pulling
        # down data that was already above it.
        out = np.minimum(out, np.maximum(raw_hwc, scale.white))
    return out.astype(scale.original_dtype)


def luminance(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape[2] == 1:
        return rgb[..., 0]
    return (
        0.2126 * rgb[..., 0]
        + 0.7152 * rgb[..., 1]
        + 0.0722 * rgb[..., 2]
    ).astype(np.float32)


def sample_indices(full_size: int, working_size: int) -> np.ndarray:
    """
    Nearest full-resolution index for each working-resolution index, using
    the same corner-aligned mapping as ``ndi.zoom`` in ``resize_preview``.
    """
    step = (full_size - 1) / max(working_size - 1, 1)
    return np.rint(np.arange(working_size) * step).astype(np.intp)


def coordinate_factor(full_size: int, working_size: int) -> float:
    """Multiplier from full-resolution to working-resolution coordinates."""
    if full_size <= 1:
        return 1.0
    return (working_size - 1) / (full_size - 1)


# Per-star spike source data that does not depend on any control value:
# (center row, center column, normalized peak level, unit color).
EmitterGeometry = tuple[float, float, float, np.ndarray]

# One star's spike source at the working resolution: (row, column,
# brightness, color, size, selection weight). Size scales the spike length,
# from 0 to 1 for the star with the longest spikes.
Emitter = tuple[float, float, float, np.ndarray, float, float]

# Selection weights at or below this count as not selected.
SELECTION_EPSILON = 1e-4


def smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


class DetectedStars:
    """
    Stars detected in the image, chosen by size (Size in image).

    Detection depends only on the image, so it is computed a single time on
    the full-resolution image and reused at every resolution. Minimum star
    diameter and Cutoff feather are always measured in full-resolution
    pixels, which makes every preview resolution select exactly the same
    stars as the full-resolution push.

    Used only from the worker thread, so its caches need no locking.
    """

    def __init__(self, rgb: np.ndarray):
        self.rgb = rgb
        lum = luminance(rgb)

        # Estimate background and noise robustly.
        self.background = float(np.median(lum))
        mad = float(np.median(np.abs(lum - self.background)))
        sigma = max(1.4826 * mad, 1e-6)

        # Fixed robust detection threshold. Star-size selection is controlled
        # by Minimum star diameter and Cutoff feather.
        threshold = self.background + 3.5 * sigma
        threshold = max(threshold, float(np.percentile(lum, 82.0)))

        candidates = lum > threshold
        del lum
        candidates = ndi.binary_opening(
            candidates, structure=np.ones((2, 2), dtype=bool)
        )
        candidates = ndi.binary_dilation(candidates, iterations=1)

        self.labels, self.count = ndi.label(candidates)
        areas = np.bincount(self.labels.ravel(), minlength=self.count + 1)
        # Equivalent diameter per label in full-resolution pixels. Index 0 is
        # the background and is never selected.
        self.diameters = 2.0 * np.sqrt(areas / np.pi)
        self.objects = ndi.find_objects(self.labels)

        self._scaled_labels: tuple[tuple[int, int], np.ndarray] | None = None
        self._emitter_geometry: dict[int, EmitterGeometry | None] = {}

    @property
    def shape(self) -> tuple[int, int]:
        return self.labels.shape

    def selection_weights(
        self, min_diameter: float, feather: float
    ) -> np.ndarray:
        """
        Per-label weights from equivalent diameter. Every star at least
        ``min_diameter`` across gets the full effect; stars up to ``feather``
        pixels smaller fade in smoothly instead of switching abruptly on.
        """
        high = max(float(min_diameter), 1e-6)
        low = max(0.0, high - max(float(feather), 0.1))
        high = max(high, low + 1e-6)
        t = np.clip((self.diameters - low) / (high - low), 0.0, 1.0)
        weights = smoothstep(t)
        weights[0] = 0.0
        return weights

    def label_map(self, shape: tuple[int, int]) -> np.ndarray:
        """Label map at the requested resolution (nearest-neighbor)."""
        shape = (int(shape[0]), int(shape[1]))
        if shape == self.shape:
            return self.labels
        if self._scaled_labels is None or self._scaled_labels[0] != shape:
            rows = sample_indices(self.shape[0], shape[0])
            cols = sample_indices(self.shape[1], shape[1])
            self._scaled_labels = (shape, self.labels[np.ix_(rows, cols)])
        return self._scaled_labels[1]

    def pixel_selection(
        self, weights: np.ndarray, shape: tuple[int, int]
    ) -> np.ndarray:
        """Per-pixel selection weight at the requested resolution."""
        selection = weights.astype(np.float32)[self.label_map(shape)]
        return ndi.maximum_filter(selection, size=3, mode="nearest")

    def emitters(
        self, weights: np.ndarray, shape: tuple[int, int]
    ) -> list[Emitter]:
        """
        One point emitter per selected star, positioned in working-resolution
        coordinates. Spike length follows the star's diameter relative to the
        largest selected star. The emitter is a point whatever the star's
        size, so a large star gets brighter spikes, never thicker ones.
        """
        selected_ids = np.flatnonzero(weights > SELECTION_EPSILON)
        selected_ids = selected_ids[selected_ids != 0]
        row_factor = coordinate_factor(self.shape[0], shape[0])
        col_factor = coordinate_factor(self.shape[1], shape[1])
        measured = []
        for component_id in selected_ids:
            geometry = self._geometry(int(component_id))
            if geometry is not None:
                measured.append((int(component_id), geometry))
        if not measured:
            return []
        diameters = np.array(
            [self.diameters[component_id] for component_id, _geometry in measured],
            dtype=np.float64,
        )
        diameter_ratio = np.clip(diameters / max(float(diameters.max()), 1e-6), 0.0, 1.0)
        sizes = 0.30 + 0.70 * np.power(diameter_ratio, 0.70)
        emitters = []
        for (component_id, geometry), size in zip(measured, sizes):
            cy, cx, peak_level, unit_color = geometry
            weight = float(weights[component_id])
            brightness = peak_level * weight
            emitters.append(
                (
                    cy * row_factor,
                    cx * col_factor,
                    brightness,
                    np.clip(unit_color * brightness, 0.0, 1.0),
                    float(size),
                    weight,
                )
            )
        return emitters

    def _geometry(self, component_id: int) -> EmitterGeometry | None:
        """Spike origin, peak and color for one star, computed on first use."""
        if component_id in self._emitter_geometry:
            return self._emitter_geometry[component_id]
        geometry = self._measure_emitter(component_id)
        self._emitter_geometry[component_id] = geometry
        return geometry

    def _measure_emitter(self, component_id: int) -> EmitterGeometry | None:
        bbox = self.objects[component_id - 1]
        if bbox is None:
            return None
        height, width = self.shape
        background = self.background
        # Work on the star's bounding box (plus margin for the 3×3 closing)
        # instead of the whole frame.
        y0 = max(bbox[0].start - 2, 0)
        y1 = min(bbox[0].stop + 2, height)
        x0 = max(bbox[1].start - 2, 0)
        x1 = min(bbox[1].stop + 2, width)
        local_rgb = self.rgb[y0:y1, x0:x1]
        local_lum = luminance(local_rgb)
        component = self.labels[y0:y1, x0:x1] == component_id
        peak = float(local_lum[component].max())

        # Boost contrast until the stellar core becomes a solid ball with a
        # clear border. The spike origin is the geometric center of that ball,
        # not the brightness-weighted center of its halo.
        normalized = np.clip(
            (local_lum - background) / max(peak - background, 1e-6),
            0.0,
            1.0,
        )
        core_ball = component & (normalized >= 0.65)
        core_ball = ndi.binary_closing(
            core_ball,
            structure=np.ones((3, 3), dtype=bool),
        )
        core_ball = ndi.binary_fill_holes(core_ball) & component

        # If noise created more than one island, keep only the largest compact
        # region, which represents the actual stellar core.
        ball_labels, ball_count = ndi.label(core_ball)
        if ball_count > 1:
            ball_areas = np.bincount(ball_labels.ravel())
            ball_areas[0] = 0
            core_ball = ball_labels == int(np.argmax(ball_areas))
        if not np.any(core_ball):
            core_ball = component

        core_y, core_x = np.nonzero(core_ball)
        if core_y.size == 0:
            return None
        cy = y0 + float(np.mean(core_y))
        cx = x0 + float(np.mean(core_x))
        peak_level = float(
            np.clip((peak - background) / max(1.0 - background, 1e-6), 0.0, 1.0)
        )
        color_sample = (
            component
            & (local_lum >= background + 0.15 * (peak - background))
            & (local_lum <= background + 0.85 * (peak - background))
        )
        if np.count_nonzero(color_sample) < 3:
            color_sample = component
        sample_weights = np.clip(
            local_lum[color_sample] - background, 1e-6, None
        )
        sampled_color = np.average(
            local_rgb[color_sample],
            axis=0,
            weights=sample_weights,
        ).astype(np.float32)
        color_peak = max(float(np.max(sampled_color)), 1e-6)
        return cy, cx, peak_level, sampled_color / color_peak


# ----- catalog stars -----------------------------------------------------------

# Siril's offline star catalog, searched with conesearch.
CATALOG_NAME = "localgaia"
CATALOG_FILE = "ssg_catalog_stars.csv"
CATALOG_FILE_WAIT = 5.0  # seconds to wait for conesearch's results file
# Catalog positions land within a pixel of the star's core, so its peak is
# searched for within this radius (full-resolution pixels).
CATALOG_PEAK_SEARCH = 3.0
# Background ring around a measured star (full-resolution pixels). The ring
# grows with the star's core so bright stars are measured outside their halo.
CATALOG_RING = (8.0, 14.0)
CATALOG_RING_WIDTH = 6.0
CATALOG_RING_MAX = 160.0
# Spike length factor of a catalog star: (its flux / the brightest selected
# star's flux) ** exponent. Length follows brightness sets the exponent, from
# 0 at 0% (equal lengths) to CATALOG_SIZE_EXPONENT_MAX at 100%, where length
# follows the square root of brightness as diffraction spikes do in telescope
# images. Stars more than CATALOG_FLUX_RATIO_FLOOR (about 7.5 magnitudes)
# fainter than the brightest selected star are sized as if they were exactly
# that much fainter.
CATALOG_SIZE_EXPONENT_MAX = 0.5
CATALOG_FLUX_RATIO_FLOOR = 2.0 ** -10


def catalog_length_exponent(length_follows_brightness: float) -> float:
    """Exponent of the catalog spike length factor for a Length follows
    brightness setting, in percent."""
    percent = min(max(float(length_follows_brightness), 0.0), 100.0)
    return percent / 100.0 * CATALOG_SIZE_EXPONENT_MAX

# Plate-solution check: the brightest catalog stars, how many are needed,
# the share that must land on a star, and how far above the background noise
# a star's peak must be.
FRAME_CHECK_STARS = 20
FRAME_CHECK_MIN_STARS = 5
FRAME_CHECK_HIT_SHARE = 0.6
FRAME_CHECK_SIGNIFICANCE = 5.0


class CatalogUnavailable(Exception):
    """Catalog brightness can't be used for this image; the message says why."""


def image_plate_solved(siril, shape: tuple[int, int]) -> bool:
    """Whether Siril can convert the loaded image's pixels to sky positions."""
    height, width = shape
    try:
        position = siril.pix2radec(width / 2.0, height / 2.0)
    except Exception:
        return False
    return position is not None and bool(np.all(np.isfinite(position)))


# A plate solution copied from another FITS file of the same image, for an
# image whose own header lost it (for example a stars-only image saved
# without a header). Siril rebuilds the plate solution from the keywords.

FITS_BLOCK_BYTES = 2880
FITS_CARD_BYTES = 80
FITS_MAX_HEADER_BLOCKS = 2000
FITS_FILE_FILTER = (
    "FITS files (*.fit *.fits *.fts *.fit.gz *.fits.gz *.fts.gz *.fz);;"
    "All files (*)"
)
# Header keywords that make up a plate solution: the standard WCS keywords,
# SIP distortion terms, and Siril's plate-solved flag and image center.
PLATE_SOLUTION_KEYWORD = re.compile(
    r"WCSAXES|CTYPE\d|CUNIT\d|CRVAL\d|CRPIX\d|CDELT\d|CROTA\d|PC\d_\d|CD\d_\d"
    r"|PV\d_\d+|PS\d_\d+|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX|EPOCH"
    r"|(?:A|B|AP|BP)_ORDER|(?:A|B)_DMAX|(?:A|B|AP|BP)_\d+_\d+"
    r"|PLTSOLVD|OBJCTRA|OBJCTDEC|RA|DEC|RA_D|DEC_D"
)
PLATE_SOLUTION_REQUIRED = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2")


class PlateSolutionError(Exception):
    """A plate solution can't be copied; the message says why."""


def card_keyword(card: str) -> str:
    """The keyword of an 80-character FITS header card."""
    return card[:8].rstrip().upper()


def card_value(card: str) -> str | None:
    """
    The value of a FITS header card as text, without its comment: strings
    unquoted, numbers and logical values as written. None for a card without
    a value; COMMENT, HISTORY and blank-keyword cards never have one.
    """
    if card[8:10] != "= " or card_keyword(card) in ("COMMENT", "HISTORY", ""):
        return None
    text = card[10:].strip()
    if not text.startswith("'"):
        return text.split("/", 1)[0].strip()
    characters: list[str] = []
    index = 1
    while index < len(text):
        if text[index] == "'":
            # A doubled quote is a quote inside the string.
            if text[index + 1 : index + 2] != "'":
                break
            index += 1
        characters.append(text[index])
        index += 1
    return "".join(characters).rstrip()


def siril_header_cards(header: str) -> list[str]:
    """
    The cards of a header string from Siril, one per line, padded to 80
    characters. sirilpy's string ends with Siril's C string terminator;
    that and any other character FITS doesn't allow are dropped, since Siril
    stops reading a header string at the first NUL.
    """
    cards: list[str] = []
    for line in header.split("\n"):
        line = "".join(character for character in line if " " <= character <= "~")
        if line.strip():
            cards.append(line.ljust(FITS_CARD_BYTES)[:FITS_CARD_BYTES])
    return cards


def header_values(cards: list[str]) -> dict[str, str]:
    """Keyword to value text, for the first card of each keyword with a value."""
    values: dict[str, str] = {}
    for card in cards:
        value = card_value(card)
        if value is not None:
            values.setdefault(card_keyword(card), value)
    return values


def _read_header_cards(handle, first_keyword: str, wrong_start: str, name: str) -> list[str]:
    """
    The cards of the FITS header at the reader's position, up to its END
    card. ``wrong_start`` is the error when the header doesn't open with
    ``first_keyword``.
    """
    cards: list[str] = []
    for _block in range(FITS_MAX_HEADER_BLOCKS):
        block = handle.read(FITS_BLOCK_BYTES)
        if not cards and block[:8].decode("ascii", errors="replace").rstrip() != first_keyword:
            raise PlateSolutionError(wrong_start)
        if len(block) < FITS_BLOCK_BYTES:
            break
        text = block.decode("ascii", errors="replace")
        for start in range(0, FITS_BLOCK_BYTES, FITS_CARD_BYTES):
            card = text[start : start + FITS_CARD_BYTES]
            if card_keyword(card) == "END":
                return cards
            cards.append(card)
    raise PlateSolutionError(f"{name} has an incomplete FITS header.")


def read_fits_image_header(path: str) -> list[str]:
    """
    The header cards describing the image in a FITS file, optionally
    gzip-compressed: the primary header, or for a tile-compressed (.fz)
    file, whose primary unit holds no image, the first extension's.
    """
    name = os.path.basename(path)
    opener = gzip.open if path.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as handle:
            cards = _read_header_cards(
                handle, "SIMPLE", f"{name} isn't a FITS file.", name
            )
            if header_values(cards).get("NAXIS", "0") == "0":
                # No image in the primary unit, so no data follows its header.
                cards = _read_header_cards(
                    handle, "XTENSION", f"{name} has no image.", name
                )
    except (OSError, EOFError, zlib.error) as exc:
        raise PlateSolutionError(f"{name} couldn't be read ({exc}).") from exc
    return cards


def header_image_size(values: dict[str, str]) -> tuple[int, int] | None:
    """(width, height) of the image a FITS header describes, if it says."""
    keys = ("ZNAXIS1", "ZNAXIS2") if values.get("ZIMAGE") == "T" else ("NAXIS1", "NAXIS2")
    try:
        return int(values[keys[0]]), int(values[keys[1]])
    except (KeyError, ValueError):
        return None


def header_rows_top_down(values: dict[str, str]) -> bool:
    """Whether a FITS header says its image rows are stored top-down."""
    return "TOP-DOWN" in values.get("ROWORDER", "").upper()


def restore_image_header(siril, header: str) -> bool:
    """Give the image loaded in Siril ``header`` again. Whether Siril took it."""
    try:
        with siril.image_lock():
            siril.set_image_metadata_from_header_string(header)
    except Exception:
        return False
    return True


def copy_plate_solution(siril, path: str, shape: tuple[int, int]) -> str:
    """
    Copy the plate solution in the FITS file ``path`` into the header of the
    image loaded in Siril, whose array is ``shape`` (rows, columns). Returns
    the image's previous header, for restore_image_header.

    The file must be plate-solved and hold an image of the same size and row
    order, such as the loaded image's original or its starless version. The
    image keeps its other keywords; any plate-solution keywords it had are
    replaced.
    """
    name = os.path.basename(path)
    cards = read_fits_image_header(path)
    values = header_values(cards)
    height, width = shape
    size = header_image_size(values)
    if size is None:
        raise PlateSolutionError(f"{name} has no image.")
    if size != (width, height):
        raise PlateSolutionError(
            f"{name} is {size[0]} × {size[1]} px, but the image is {width} × "
            f"{height} px. Use a file with the same size and crop, such as the "
            "original image or its starless version."
        )
    if any(keyword not in values for keyword in PLATE_SOLUTION_REQUIRED):
        raise PlateSolutionError(f"{name} isn't plate-solved.")

    try:
        previous = siril.get_image_fits_header()
    except Exception as exc:
        raise PlateSolutionError(
            f"Siril didn't provide the image's FITS header ({exc})."
        ) from exc
    if not previous:
        raise PlateSolutionError("Siril didn't provide the image's FITS header.")
    image_cards = siril_header_cards(previous)
    if header_rows_top_down(header_values(image_cards)) != header_rows_top_down(values):
        raise PlateSolutionError(
            f"{name} stores its image rows in the opposite order to the image, "
            "so its plate solution doesn't apply."
        )

    kept = [
        card
        for card in image_cards
        if card_keyword(card) != "END"
        and not PLATE_SOLUTION_KEYWORD.fullmatch(card_keyword(card))
    ]
    solution = [card for card in cards if PLATE_SOLUTION_KEYWORD.fullmatch(card_keyword(card))]
    header = "\n".join(kept + solution + ["END".ljust(FITS_CARD_BYTES)])
    try:
        with siril.image_lock():
            siril.set_image_metadata_from_header_string(header)
    except Exception as exc:
        raise PlateSolutionError(f"Siril didn't accept the plate solution ({exc}).") from exc
    if not image_plate_solved(siril, shape):
        restore_image_header(siril, previous)
        raise PlateSolutionError(f"Siril didn't load the plate solution from {name}.")
    return previous


def read_catalog_csv(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Right ascension and declination (degrees) and magnitude of each star in
    a conesearch CSV file. Rows without usable values are skipped.
    """
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        lines = [
            line
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not lines:
        raise CatalogUnavailable("Siril's catalog search returned an empty file.")
    table = csv.reader(lines)
    header = [name.strip().lower() for name in next(table)]
    try:
        columns = [header.index(name) for name in ("ra", "dec", "mag")]
    except ValueError:
        raise CatalogUnavailable(
            "Siril's catalog search returned unexpected columns: "
            + ", ".join(header)
            + "."
        ) from None
    values = []
    for row in table:
        try:
            star = [float(row[column]) for column in columns]
        except (IndexError, ValueError):
            continue
        if np.all(np.isfinite(star)):
            values.append(star)
    stars = np.array(values, dtype=np.float64).reshape(-1, 3)
    return stars[:, 0], stars[:, 1], stars[:, 2]


def wait_for_file(path: str, since: float, timeout: float) -> bool:
    """
    Whether ``path`` is written at or after ``since`` and stops growing
    within ``timeout`` seconds.
    """
    deadline = time.monotonic() + timeout
    last_size = -1
    while True:
        with contextlib.suppress(OSError):
            if os.path.getmtime(path) >= since - 1.0:
                size = os.path.getsize(path)
                if size > 0 and size == last_size:
                    return True
                last_size = size
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def clear_catalog_markers(siril) -> None:
    """
    Remove the markers conesearch draws on Siril's display. conesearch keeps
    its results in Siril's temporary annotations, which "show -clear"
    empties.
    """
    with contextlib.suppress(Exception):
        siril.cmd("show", "-clear")


def search_catalog(
    siril, depth: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Right ascension, declination and magnitude of the stars in the loaded
    image's field, down to magnitude ``depth``, from Siril's local Gaia
    catalog.

    conesearch runs inside a Siril command script, where it writes its
    results without drawing markers on Siril's display or switching on its
    annotations. If Siril can't run the script, conesearch runs directly and
    its markers are cleared; Siril's annotation display then stays on.

    The results file goes to a temporary folder, or to Siril's working
    directory when the temporary path contains spaces, and is deleted after
    reading.
    """
    temp_dir = tempfile.mkdtemp(prefix="ssg_catalog_")
    try:
        results_path = os.path.join(temp_dir, CATALOG_FILE)
        out = results_path
        if " " in results_path:
            out = CATALOG_FILE
            results_path = os.path.join(siril.get_siril_wd(), CATALOG_FILE)
        search = ("conesearch", f"{depth:g}", f"-cat={CATALOG_NAME}", f"-out={out}")

        script_path = os.path.join(temp_dir, "catalog_search.ssf")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write("requires 1.4.0\n" + " ".join(search) + "\n")
        since = time.time()
        try:
            siril.cmd(f"@{script_path}")
            found = wait_for_file(results_path, since, CATALOG_FILE_WAIT)
        except Exception:
            found = False

        if not found:
            since = time.time()
            try:
                siril.cmd(*search)
            except Exception as exc:
                raise CatalogUnavailable(
                    f"Siril's catalog search failed ({exc}). Catalog brightness "
                    "needs Siril's local Gaia catalog, which Siril's catalog "
                    "installer script installs."
                ) from exc
            clear_catalog_markers(siril)
            found = wait_for_file(results_path, since, CATALOG_FILE_WAIT)
        if not found:
            raise CatalogUnavailable("Siril's catalog search didn't write its results.")
        try:
            return read_catalog_csv(results_path)
        finally:
            with contextlib.suppress(OSError):
                os.remove(results_path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def catalog_star_positions(
    siril, depth: float, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pixel positions x and y, as Siril's radec2pix reports them, and
    magnitudes of the catalog stars down to ``depth`` that fall on the image.
    """
    ra, dec, magnitudes = search_catalog(siril, depth)
    height, width = shape
    stars = []
    for index in range(ra.size):
        try:
            position = siril.radec2pix(float(ra[index]), float(dec[index]))
        except Exception as exc:
            raise CatalogUnavailable(
                f"Siril couldn't place catalog stars on the image ({exc})."
            ) from exc
        if position is None:
            continue
        x, y = float(position[0]), float(position[1])
        if 0.0 <= x <= width and 0.0 <= y <= height:
            stars.append((x, y, float(magnitudes[index])))
    if not stars:
        raise CatalogUnavailable(
            f"No catalog stars brighter than magnitude {depth:g} fall on the image."
        )
    positions = np.array(stars, dtype=np.float64)
    return positions[:, 0], positions[:, 1], positions[:, 2]


class StarMeasurement(NamedTuple):
    """A catalog star measured in the image against its local background."""

    # Peak above the local background, as a share of the headroom above it.
    peak_level: float
    # Star color with its brightest channel at 1.
    unit_color: np.ndarray
    # Radius of the area brighter than half the peak, in pixels.
    core_radius: float
    # Radius of the area brighter than 15% of the peak, in pixels.
    extent_radius: float
    # Peak above the local background, in units of the background noise.
    significance: float
    # Whether the peak is the brightest pixel around the star's core, within
    # 2% of the star's contrast.
    is_local_maximum: bool


def connected_region(mask: np.ndarray, flat_index: int) -> np.ndarray:
    """The connected part of ``mask`` that contains ``flat_index``."""
    labels, _count = ndi.label(mask)
    return labels == labels.flat[flat_index]


def measure_catalog_star(
    rgb: np.ndarray, row: float, column: float
) -> StarMeasurement:
    """
    Measure the star at a catalog position (full-resolution pixels) against
    the median of a ring around it. The ring starts just outside a small
    star and moves out with the star's core, so stars on bright nebulosity
    and stars with large halos are both measured above their surroundings.
    """
    height, width, channels = rgb.shape
    center_row = int(np.clip(round(row), 0, height - 1))
    center_column = int(np.clip(round(column), 0, width - 1))
    ring_inner, ring_outer = CATALOG_RING
    for _attempt in range(4):
        reach = int(np.ceil(ring_outer)) + 1
        y0, y1 = max(center_row - reach, 0), min(center_row + reach + 1, height)
        x0, x1 = max(center_column - reach, 0), min(center_column + reach + 1, width)
        local_rgb = rgb[y0:y1, x0:x1]
        local_lum = luminance(local_rgb)
        distance = np.hypot(
            np.arange(y0, y1)[:, None] - row, np.arange(x0, x1)[None, :] - column
        )
        ring = (distance >= ring_inner) & (distance <= ring_outer)
        if np.count_nonzero(ring) < 8:
            # Next to an image corner: use the darkest quarter of the window.
            ring = local_lum <= np.percentile(local_lum, 25.0)
        ring_values = local_lum[ring]
        background = float(np.median(ring_values))
        noise = max(1.4826 * float(np.median(np.abs(ring_values - background))), 1e-3)
        peak_index = int(
            np.argmax(np.where(distance <= CATALOG_PEAK_SEARCH, local_lum, -np.inf))
        )
        peak = float(local_lum.flat[peak_index])
        contrast = peak - background
        if contrast <= 1e-4:
            return StarMeasurement(
                0.0, np.ones(channels, np.float32), 0.0, 0.0, 0.0, False
            )
        core = connected_region(local_lum >= background + 0.5 * contrast, peak_index)
        core_radius = float(np.sqrt(np.count_nonzero(core) / np.pi))
        needed_inner = max(CATALOG_RING[0], 3.0 * core_radius + 4.0)
        if needed_inner <= ring_inner + 1.0 or ring_outer >= CATALOG_RING_MAX:
            break
        ring_inner = min(needed_inner, CATALOG_RING_MAX - CATALOG_RING_WIDTH)
        ring_outer = ring_inner + CATALOG_RING_WIDTH

    extent = connected_region(local_lum >= background + 0.15 * contrast, peak_index)
    extent_radius = float(np.sqrt(np.count_nonzero(extent) / np.pi))
    # Saturated cores vary by a fraction of a percent, so the peak only needs
    # to come within 2% of the star's contrast of the brightest pixel nearby.
    nearby_peak = float(
        local_lum[distance <= CATALOG_PEAK_SEARCH + 2.0 * core_radius + 2.0].max()
    )
    is_local_maximum = peak >= nearby_peak - 0.02 * contrast

    # Color from the star's flanks, between 15% and 85% of its peak, where
    # neither the background nor a saturated core dominates. The local
    # background color is removed so nebulosity doesn't tint the star.
    sample = extent & (local_lum <= background + 0.85 * contrast)
    if np.count_nonzero(sample) < 3:
        sample = core
    background_rgb = np.median(local_rgb[ring], axis=0)
    color = np.average(
        np.clip(local_rgb[sample] - background_rgb, 0.0, None),
        axis=0,
        weights=np.clip(local_lum[sample] - background, 1e-6, None),
    )
    color_peak = float(np.max(color))
    unit_color = (
        (color / color_peak).astype(np.float32)
        if color_peak > 1e-6
        else np.ones(channels, np.float32)
    )
    return StarMeasurement(
        peak_level=float(np.clip(contrast / max(1.0 - background, 1e-6), 0.0, 1.0)),
        unit_color=unit_color,
        core_radius=core_radius,
        extent_radius=extent_radius,
        significance=contrast / noise,
        is_local_maximum=is_local_maximum,
    )


def catalog_rows(
    rgb: np.ndarray, x: np.ndarray, y: np.ndarray, magnitudes: np.ndarray
) -> tuple[np.ndarray, bool]:
    """
    Image rows of catalog stars from radec2pix's y, and whether they come
    from the vertically flipped frame.

    radec2pix measures y from the top of the image as Siril displays it,
    with pixel centers at .5, which matches this script's top-down rows for
    images stored bottom-up, the FITS default. The brightest stars are
    checked against the image; if only the vertically flipped frame lines
    up, it is used instead.
    """
    height = rgb.shape[0]
    columns = x - 0.5
    frames = (y - 0.5, height - y - 0.5)
    brightest = np.argsort(magnitudes, kind="stable")[:FRAME_CHECK_STARS]
    if brightest.size < FRAME_CHECK_MIN_STARS:
        return frames[0], False
    shares = []
    for rows in frames:
        hits = 0
        for index in brightest:
            measurement = measure_catalog_star(rgb, rows[index], columns[index])
            hits += (
                measurement.significance >= FRAME_CHECK_SIGNIFICANCE
                and measurement.is_local_maximum
            )
        shares.append(hits / brightest.size)
    if shares[0] >= FRAME_CHECK_HIT_SHARE and shares[0] >= shares[1]:
        return frames[0], False
    if shares[1] >= FRAME_CHECK_HIT_SHARE:
        return frames[1], True
    raise CatalogUnavailable(
        "The catalog stars don't line up with the stars in the image. If the "
        "image was cropped, rotated or resized after plate solving, solve it "
        "again."
    )


class CatalogStars:
    """
    Stars from Siril's star catalog, placed on the image with its plate
    solution and chosen by magnitude (Catalog brightness).

    Each star is measured once, on the full-resolution image, at its catalog
    position. A fainter catalog star within a brighter star's core, which
    the image can't separate from it, is folded into the brighter star: one
    set of spikes, with their combined brightness.

    Used only from the worker thread.
    """

    def __init__(
        self,
        rgb: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        magnitudes: np.ndarray,
    ):
        self.rgb = rgb
        self.shape = rgb.shape[:2]
        x = np.asarray(x, dtype=np.float64)
        magnitudes = np.asarray(magnitudes, dtype=np.float64)
        rows, self.flipped = catalog_rows(
            rgb, x, np.asarray(y, dtype=np.float64), magnitudes
        )
        columns = x - 0.5

        order = np.argsort(magnitudes, kind="stable")
        rows, columns, magnitudes = rows[order], columns[order], magnitudes[order]
        flux = np.power(10.0, -0.4 * magnitudes)
        merged = np.zeros(magnitudes.size, dtype=bool)
        tree = cKDTree(np.column_stack([rows, columns])) if magnitudes.size else None
        kept: list[int] = []
        measurements: list[StarMeasurement] = []
        total_flux: list[float] = []
        for index in range(magnitudes.size):
            if merged[index]:
                continue
            measurement = measure_catalog_star(rgb, rows[index], columns[index])
            star_flux = float(flux[index])
            merge_radius = measurement.core_radius + CATALOG_PEAK_SEARCH
            for neighbor in tree.query_ball_point((rows[index], columns[index]), merge_radius):
                if neighbor > index and not merged[neighbor]:
                    merged[neighbor] = True
                    star_flux += float(flux[neighbor])
            kept.append(index)
            measurements.append(measurement)
            total_flux.append(star_flux)

        self.rows = rows[kept]
        self.columns = columns[kept]
        self.magnitudes = -2.5 * np.log10(np.array(total_flux, dtype=np.float64))
        self.peak_levels = np.array([m.peak_level for m in measurements], dtype=np.float64)
        self.unit_colors = [m.unit_color for m in measurements]
        self.extent_radii = np.array(
            [m.extent_radius for m in measurements], dtype=np.float64
        )

    def selection_weights(
        self, magnitude_limit: float, magnitude_fade: float
    ) -> np.ndarray:
        """
        Per-star weights from catalog magnitude. Every star at least as bright
        as ``magnitude_limit`` gets the full effect; stars up to
        ``magnitude_fade`` magnitudes fainter fade in smoothly.
        """
        limit = float(magnitude_limit)
        fade = max(float(magnitude_fade), 0.0)
        if fade <= 1e-6:
            return (self.magnitudes <= limit).astype(np.float64)
        t = np.clip((limit + fade - self.magnitudes) / fade, 0.0, 1.0)
        return smoothstep(t)

    def emitters(
        self,
        weights: np.ndarray,
        shape: tuple[int, int],
        length_exponent: float = catalog_length_exponent(
            DEFAULT_SETTINGS["length_follows_brightness"]
        ),
    ) -> list[Emitter]:
        """
        One point emitter per selected star, positioned in working-resolution
        coordinates. Spike length follows the star's catalog flux relative to
        the brightest selected star, raised to ``length_exponent``.
        """
        selected = np.flatnonzero(weights > SELECTION_EPSILON)
        if selected.size == 0:
            return []
        row_factor = coordinate_factor(self.shape[0], shape[0])
        col_factor = coordinate_factor(self.shape[1], shape[1])
        magnitudes = self.magnitudes[selected]
        flux_ratio = np.power(10.0, -0.4 * (magnitudes - magnitudes.min()))
        sizes = np.power(
            np.clip(flux_ratio, CATALOG_FLUX_RATIO_FLOOR, 1.0), float(length_exponent)
        )
        emitters = []
        for index, size in zip(selected, sizes):
            weight = float(weights[index])
            brightness = float(self.peak_levels[index]) * weight
            emitters.append(
                (
                    float(self.rows[index]) * row_factor,
                    float(self.columns[index]) * col_factor,
                    brightness,
                    np.clip(self.unit_colors[index] * brightness, 0.0, 1.0),
                    float(size),
                    weight,
                )
            )
        return emitters

    def pixel_selection(
        self, weights: np.ndarray, shape: tuple[int, int]
    ) -> np.ndarray:
        """
        Per-pixel selection weight at the requested resolution: a disc over
        each selected star, out to the star's faint edge.
        """
        selection = np.zeros(shape, dtype=np.float32)
        row_factor = coordinate_factor(self.shape[0], shape[0])
        col_factor = coordinate_factor(self.shape[1], shape[1])
        scale = 0.5 * (row_factor + col_factor)
        for index in np.flatnonzero(weights > SELECTION_EPSILON):
            center_row = float(self.rows[index]) * row_factor
            center_column = float(self.columns[index]) * col_factor
            radius = max(float(self.extent_radii[index]) * scale, 1.5)
            y0 = max(int(np.floor(center_row - radius)), 0)
            y1 = min(int(np.ceil(center_row + radius)) + 1, shape[0])
            x0 = max(int(np.floor(center_column - radius)), 0)
            x1 = min(int(np.ceil(center_column + radius)) + 1, shape[1])
            if y0 >= y1 or x0 >= x1:
                continue
            disc = (
                (np.arange(y0, y1)[:, None] - center_row) ** 2
                + (np.arange(x0, x1)[None, :] - center_column) ** 2
            ) <= radius * radius
            region = selection[y0:y1, x0:x1]
            np.maximum(region, np.where(disc, np.float32(weights[index]), 0.0), out=region)
        return selection


# Samples per arm length in the falloff lookup table.
SPIKE_FALLOFF_STEPS = 4096


def spike_falloff_table() -> np.ndarray:
    """
    Brightness falloff along a spike arm at fractional distances
    0, 1/SPIKE_FALLOFF_STEPS, …, 1 from the star center to the arm tip,
    followed by one zero entry for everything beyond the tip.
    """
    fraction = np.linspace(0.0, 1.0, SPIKE_FALLOFF_STEPS + 1)
    falloff = np.exp(-fraction / 0.48) * np.power(1.0 - fraction, 0.35)
    return np.append(falloff, 0.0).astype(np.float32)


def arm_pixels(
    cy: float, cx: float, theta: float, distances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest pixel (row, column) for each sample along one spike arm."""
    xs = cx + np.cos(theta) * distances
    # Rows run top-down, so subtracting makes angles counter-clockwise on
    # screen.
    ys = cy - np.sin(theta) * distances
    return np.rint(ys).astype(int), np.rint(xs).astype(int)


def spike_width_gain(width: float) -> float:
    """
    Brightness scale for spike lines widened by ``width`` full-resolution
    pixels.

    Widening a line spreads its light sideways and lowers its peak. The scale
    is chosen so that an axis-aligned four-spike cross, drawn as one-pixel
    lines and blurred by ``width``, peaks at full brightness at its center.
    It depends only on the width, so spike brightness is independent of the
    image content, the spike count, the angle and the preview resolution.
    """
    width = float(width)
    if width <= 0.05:
        return 1.0
    # gaussian_filter's kernel radius, plus a margin so every arm reaches
    # beyond the kernel's reach from the center.
    radius = int(4.0 * width + 0.5) + 2
    size = 2 * radius + 1
    reference = np.zeros((size, size), dtype=np.float32)
    distances = np.arange(0.0, radius + 1.0, 0.75, dtype=np.float32)
    for arm in range(4):
        yy, xx = arm_pixels(radius, radius, arm * (np.pi / 2.0), distances)
        valid = (xx >= 0) & (xx < size) & (yy >= 0) & (yy < size)
        reference[yy[valid], xx[valid]] = 1.0
    widened = ndi.gaussian_filter(reference, sigma=width, mode="constant")
    return 1.0 / max(float(widened.max()), 1e-6)


# Sample spacing of spike cross profiles, in working pixels. Profiles are
# read by rounding to the nearest sample; along an axis-aligned line every
# pixel has the same offset, so this rounding error does not average out and
# must stay small.
SPIKE_PROFILE_STEP = 0.002


def pixel_footprint(theta: float) -> tuple[float, float]:
    """
    Widths of the two boxes whose convolution is a unit square pixel's
    footprint seen across a line at angle ``theta`` (radians): a trapezoid
    spanning |cos θ| + |sin θ| pixels. Returned largest first.
    """
    cos_width = abs(float(np.cos(theta)))
    sin_width = abs(float(np.sin(theta)))
    return max(cos_width, sin_width), min(cos_width, sin_width)


def spike_cross_extent(line_width: float, sigma: float, theta: float = 0.0) -> float:
    """Distance from a line's center, in working pixels, where its profile ends."""
    wide, narrow = pixel_footprint(theta)
    return 0.5 * float(line_width) + 0.5 * (wide + narrow) + 3.0 * max(float(sigma), 1e-3)


def spike_cross_profile(
    line_width: float,
    sigma: float,
    theta: float = 0.0,
    extent: float | None = None,
    step: float = SPIKE_PROFILE_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Brightness across a spike line at angle ``theta`` (radians) by distance
    from its center line, in working pixels, sampled every ``step`` pixels
    from 0 to ``extent`` (by default ``spike_cross_extent``).

    The line is ``line_width`` pixels wide and widened by a Gaussian of
    ``sigma`` pixels. Each pixel gets the line's average over the pixel's
    area, using the pixel's true footprint across the line at this angle.
    The pixels a line crosses therefore share exactly its light, so thin and
    sub-pixel lines carry the same light at every angle and position. The
    profile integrates to ``line_width``: a line carries the same light
    however wide it is drawn.
    """
    sigma = max(float(sigma), 1e-3)
    half_line = 0.5 * float(line_width)
    wide, narrow = pixel_footprint(theta)
    if extent is None:
        extent = spike_cross_extent(line_width, sigma, theta)
    offsets = np.linspace(0.0, extent, max(int(extent / step), 2) + 1)

    gaussian_peak = 1.0 / np.sqrt(2.0 * np.pi)

    def gaussian_antiderivative_2(t: np.ndarray) -> np.ndarray:
        # Second antiderivative of the Gaussian density.
        z = t / sigma
        return t * ndtr(z) + sigma * gaussian_peak * np.exp(-0.5 * z * z)

    def gaussian_antiderivative_3(t: np.ndarray) -> np.ndarray:
        # Third antiderivative of the Gaussian density.
        z = t / sigma
        return 0.5 * (
            (t * t + sigma * sigma) * ndtr(z)
            + t * sigma * gaussian_peak * np.exp(-0.5 * z * z)
        )

    # The line (a box), the pixel footprint (one or two boxes, normalized to
    # unit area) and the Gaussian, convolved: alternating sums of the
    # Gaussian's antiderivatives at the box edges.
    signs = (1.0, -1.0)
    values = np.zeros_like(offsets)
    if narrow < 1e-4:
        # Axis-aligned line: the footprint is a single box.
        for line_sign in signs:
            for wide_sign in signs:
                values += line_sign * wide_sign * gaussian_antiderivative_2(
                    offsets + line_sign * half_line + wide_sign * 0.5 * wide
                )
        values /= wide
    else:
        for line_sign in signs:
            for wide_sign in signs:
                for narrow_sign in signs:
                    values += line_sign * wide_sign * narrow_sign * gaussian_antiderivative_3(
                        offsets
                        + line_sign * half_line
                        + wide_sign * 0.5 * wide
                        + narrow_sign * 0.5 * narrow
                    )
        values /= wide * narrow
    # Lower the profile so it reaches zero at its edge without a visible
    # step, then restore its total light.
    values = np.clip(values - values[-1], 0.0, None)
    spacing = offsets[1] - offsets[0]
    total = spacing * (2.0 * values.sum() - values[0])
    if total > 0.0:
        values *= float(line_width) / total
    return offsets, values


def overlap_width(offsets: np.ndarray, values: np.ndarray) -> float:
    """
    Effective width of a symmetric line profile for overlap losses.

    ``values`` sample the profile G from its center line outward at
    ``offsets``. Returns the integral of min(G(u), G(v)) over the plane for G
    scaled to unit light. Two such lines of equal brightness crossing at
    angle phi lose overlap_width / sin(phi) of light when combined by taking
    the brighter value, so the loss is proportional to this width.
    """
    spacing = float(offsets[1] - offsets[0])
    # Both sides of the profile, brightest first.
    samples = np.sort(np.concatenate([values[:0:-1], values]))[::-1]
    # Layer cake: at each brightness level, the squared width of the part of
    # the profile above it.
    drops = samples - np.append(samples[1:], 0.0)
    widths = np.arange(1, samples.size + 1) * spacing
    light = spacing * float(samples.sum())
    return float((widths * widths * drops).sum() / max(light, 1e-12))


def preview_overlap_gain(
    render_scale: float,
    width: float,
    arm_angles: np.ndarray,
    preview_offsets: np.ndarray,
    preview_profiles: list[np.ndarray],
) -> float:
    """
    Share of the light dropped where spikes overlap that a reduced preview
    adds back.

    Where spikes of different stars cross, combining them by the brighter
    value drops the dimmer spike's light over the area where the lines
    overlap, and that area grows with the line width. A reduced preview
    draws thin lines wider than they are at full resolution (a line cannot
    be narrower than a preview pixel), so it would drop more light than the
    full-resolution result. Adding back this share of the dropped light
    scales the loss to the full-resolution amount.

    The gain is 0 at full resolution and close to 0 for lines wide enough
    to be resolved in the preview. ``preview_profiles`` are the arms' cross
    profiles at the preview scale, sampled at ``preview_offsets``.
    """
    if render_scale >= 1.0:
        return 0.0
    width_ratios = []
    for theta, preview_values in zip(arm_angles, preview_profiles):
        full_offsets, full_values = spike_cross_profile(1.0, width, theta, step=0.01)
        full_width = overlap_width(full_offsets, full_values)
        # Preview width converted to full-resolution pixels.
        preview_width = overlap_width(preview_offsets, preview_values) / render_scale
        width_ratios.append(full_width / max(preview_width, 1e-12))
    return float(np.clip(1.0 - np.mean(width_ratios), 0.0, 1.0))


def strip_pixels(
    cy: np.ndarray,
    cx: np.ndarray,
    along_x: np.ndarray,
    along_y: np.ndarray,
    along_start: float,
    along_end: np.ndarray,
    half_width: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pixel centers inside a batch of rotated rectangles, one per spike arm.

    Arm ``i`` starts at (cy[i], cx[i]) and runs along the unit direction
    (along_x[i], along_y[i]), given as (column, row) components, from
    ``along_start`` to ``along_end[i]``, extending ``half_width`` to either
    side. Returns, for every covered pixel, the arm index, the flat pixel
    index (row * width + column), the distance along the arm and the
    absolute distance across it. Each pixel appears once per arm.
    """
    height, width = shape
    across_x, across_y = -along_y, along_x

    # Rows each rectangle spans, expanded to one entry per (arm, row).
    row_low = (
        cy
        + np.minimum(along_y * along_start, along_y * along_end)
        - np.abs(across_y) * half_width
    )
    row_high = (
        cy
        + np.maximum(along_y * along_start, along_y * along_end)
        + np.abs(across_y) * half_width
    )
    first_row = np.maximum(np.ceil(row_low), 0.0)
    last_row = np.minimum(np.floor(row_high), height - 1.0)
    row_counts = np.clip(last_row - first_row + 1.0, 0.0, None).astype(np.intp)
    arm_of_row = np.repeat(np.arange(cy.size), row_counts)
    row_starts = np.cumsum(row_counts) - row_counts
    rows = np.repeat(first_row.astype(np.intp), row_counts) + (
        np.arange(arm_of_row.size) - np.repeat(row_starts, row_counts)
    )
    row_offsets = rows - cy[arm_of_row]
    row_along_x = along_x[arm_of_row]
    row_along_y = along_y[arm_of_row]
    row_across_x = across_x[arm_of_row]
    row_across_y = across_y[arm_of_row]

    # Intersect each row with both pairs of rectangle edges. Each constraint
    # has the form low <= coefficient * dx + offset <= high.
    dx_low = np.full(rows.shape, -np.inf)
    dx_high = np.full(rows.shape, np.inf)
    for coefficient, offset, low, high in (
        (row_along_x, row_along_y * row_offsets, along_start, along_end[arm_of_row]),
        (row_across_x, row_across_y * row_offsets, -half_width, half_width),
    ):
        sloped = np.abs(coefficient) > 1e-9
        divisor = np.where(sloped, coefficient, 1.0)
        bound_a = (low - offset) / divisor
        bound_b = (high - offset) / divisor
        # A constraint with no x term either holds for the whole row or
        # for none of it.
        inside = (offset >= low) & (offset <= high)
        dx_low = np.maximum(
            dx_low,
            np.where(
                sloped,
                np.minimum(bound_a, bound_b),
                np.where(inside, -np.inf, np.inf),
            ),
        )
        dx_high = np.minimum(
            dx_high,
            np.where(
                sloped,
                np.maximum(bound_a, bound_b),
                np.where(inside, np.inf, -np.inf),
            ),
        )
    row_cx = cx[arm_of_row]
    first_col = np.maximum(np.ceil(row_cx + dx_low), 0.0)
    last_col = np.minimum(np.floor(row_cx + dx_high), width - 1.0)
    # Rows the rectangle misses have infinite bounds; they get no pixels.
    first_col = np.where(np.isfinite(first_col), first_col, 0.0)
    last_col = np.where(np.isfinite(last_col), last_col, -1.0)
    col_counts = np.clip(last_col - first_col + 1.0, 0.0, None).astype(np.intp)

    # Position of each row's first pixel relative to its arm. Along a row,
    # each step right adds the arm direction's column component.
    first_col_offsets = first_col - row_cx
    row_first_along = first_col_offsets * row_along_x + row_offsets * row_along_y
    row_first_across = (
        first_col_offsets * row_across_x + row_offsets * row_across_y
    )

    arm_index = np.repeat(arm_of_row, col_counts)
    run_starts = np.cumsum(col_counts) - col_counts
    step = (np.arange(arm_index.size) - np.repeat(run_starts, col_counts)).astype(
        np.float32
    )
    pixel_index = (
        np.repeat(rows * width + first_col.astype(np.intp), col_counts)
        + step.astype(np.intp)
    )
    along = np.repeat(row_first_along.astype(np.float32), col_counts)
    along += step * np.repeat(row_along_x.astype(np.float32), col_counts)
    across = np.repeat(row_first_across.astype(np.float32), col_counts)
    across += step * np.repeat(row_across_x.astype(np.float32), col_counts)
    np.abs(across, out=across)
    return arm_index, pixel_index, along, across


# Upper bound on pixels rasterized per batch, which caps temporary memory.
SPIKE_BATCH_PIXELS = 4_000_000


class SpikeArms(NamedTuple):
    """
    The arms of a spike pattern: directions in radians, counter-clockwise
    from the pattern's angle, and lengths relative to the spike length.
    """

    directions: np.ndarray
    length_ratios: np.ndarray


def spike_pattern_arms(pattern: str, secondary_length_ratio: float = 1.0) -> SpikeArms:
    """
    Arms of a pattern from SPIKE_PATTERNS. Arms listed in
    SECONDARY_LENGTH_PATTERNS use ``secondary_length_ratio``.

    - "4", "6", "8": evenly spaced arms starting at the angle; in the 6 and
      8-spike patterns every second arm (1, 3, 5, …) is secondary.
    - "jwst": six main arms 60° apart, one pair perpendicular to the angle,
      from the edges of the hexagonal mirror segments; a secondary pair along
      the angle, from the vertical secondary-mirror strut. At angle 0 the main
      pair is vertical and the short pair horizontal.
    - "roman": twelve arms in pairs ROMAN_PAIR_HALF_ANGLE either side of every
      multiple of 60°, one pair per secondary-mirror strut.
    """
    secondary_length_ratio = max(float(secondary_length_ratio), 0.0)
    if pattern in ("4", "6", "8"):
        count = int(pattern)
        directions = np.arange(count) * (2.0 * np.pi / count)
        ratios = np.ones(count)
        if pattern != "4":
            ratios[1::2] = secondary_length_ratio
    elif pattern == "jwst":
        directions = np.deg2rad(np.array([30.0, 90.0, 150.0, 210.0, 270.0, 330.0, 0.0, 180.0]))
        ratios = np.array([1.0] * 6 + [secondary_length_ratio] * 2)
    elif pattern == "roman":
        centers = 60.0 * np.arange(6)
        degrees = np.sort(
            np.concatenate([centers - ROMAN_PAIR_HALF_ANGLE, centers + ROMAN_PAIR_HALF_ANGLE])
            % 360.0
        )
        directions = np.deg2rad(degrees)
        ratios = np.ones(degrees.size)
    else:
        raise ValueError(f"Unknown spike pattern {pattern!r}")
    return SpikeArms(directions, ratios)


def smallest_arm_gap(directions: np.ndarray) -> float:
    """Smallest angle, in radians, between neighboring arm directions."""
    if directions.size < 2:
        return 2.0 * np.pi
    ordered = np.sort(np.mod(directions, 2.0 * np.pi))
    gaps = np.diff(np.append(ordered, ordered[0] + 2.0 * np.pi))
    return float(gaps.min())


def fringe_scales(fringes: float, channels: int) -> np.ndarray:
    """
    Per-channel wavelength scale of the fringe pattern and arm length:
    FRINGE_WAVELENGTH_RATIOS with their difference from 1 scaled by
    ``fringes`` (0–1). Mono images use the green scale, 1.
    """
    if channels != 3:
        return np.ones(channels)
    ratios = np.array(FRINGE_WAVELENGTH_RATIOS)
    return 1.0 + (ratios - 1.0) * float(fringes)


def fringe_depths(
    fringes: float,
    spacing: float,
    width: float,
    render_scale: float,
    arm_angles: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """
    Depth of the bead pattern for each arm direction (rows) and channel
    (columns): ``fringes`` reduced by the spike-width blur, a half-pixel
    anti-aliasing blur, and averaging over a working pixel's footprint along
    the arm. Beads fade out before they become finer than the pixels can
    show, so they average out instead of producing moiré, and reduced
    previews match full resolution averaged down.
    """
    depths = np.zeros((arm_angles.size, scales.size))
    blur_variance = (width * render_scale) ** 2 + FRINGE_ANTIALIAS_SIGMA**2
    for row, theta in enumerate(arm_angles):
        wide, narrow = pixel_footprint(theta)
        for column, scale in enumerate(scales):
            # Bead frequency, in cycles per working pixel.
            frequency = 1.0 / (spacing * scale * render_scale)
            if wide * frequency >= 1.0:
                continue  # beyond the footprint's main lobe: no beads
            blur = np.exp(-2.0 * np.pi**2 * blur_variance * frequency**2)
            footprint = np.sinc(wide * frequency) * np.sinc(narrow * frequency)
            depths[row, column] = fringes * blur * footprint
    return depths


def fringe_channel_levels(
    level: np.ndarray,
    along: np.ndarray,
    falloff_steps: np.ndarray,
    falloff_table: np.ndarray,
    channel_scales: np.ndarray,
    channel_gain: np.ndarray,
    depths: np.ndarray,
    bead_steps: np.ndarray,
) -> list[np.ndarray]:
    """
    Brightness of each gathered pixel in each channel with diffraction
    fringes: the cross-section ``level`` times the channel's falloff along
    its own arm length, its bead pattern 1 + depth·cos(phase), and its gain.
    ``along`` is the distance from the star in working pixels (negative
    behind it), ``falloff_steps`` the falloff table steps per working pixel
    of each pixel's arm, and ``depths`` the bead depth per pixel (rows) and
    channel (columns).
    """
    distance = np.maximum(along, 0.0)
    falloff_last = falloff_table.size - 1
    levels = []
    for channel, scale in enumerate(channel_scales):
        index = np.minimum(
            distance * (falloff_steps / np.float32(scale)) + 0.5, falloff_last
        ).astype(np.intp)
        beads = np.cos(distance * bead_steps[channel])
        beads *= depths[:, channel]
        beads += 1.0
        levels.append(level * falloff_table[index] * beads * channel_gain[channel])
    return levels


def draw_point_emitter_spikes(
    shape: tuple[int, int, int],
    emitters: list[Emitter],
    length: float,
    width: float,
    angle_degrees: float,
    arms: SpikeArms | None = None,
    render_scale: float = 1.0,
    fringes: float = 0.0,
    fringe_spacing: float = DEFAULT_SETTINGS["fringe_spacing"],
) -> np.ndarray:
    """
    Draw the arms of ``arms`` (by default the 4-spike pattern) from each
    point emitter, rotated by ``angle_degrees``. Each emitter's size scales
    its arm lengths.

    ``fringes`` (0–1) adds diffraction fringes: the brightness along each arm
    is modulated by beads ``fringe_spacing`` full-resolution pixels apart in
    green light. In color images each channel's beads are spaced, and its
    arms lengthened, in proportion to its wavelength (see fringe_scales), and
    its brightness divided by the same factor so every channel carries the
    same light. The beads therefore separate into color bands away from the
    star while the spikes stay neutral overall.

    Each arm is drawn directly at its final width, and overlapping arms
    combine by taking the brighter value. Where the arms meet at the star
    they therefore stay as bright as a single arm instead of adding up into
    a bright blob over the star.

    ``length`` and ``width`` are in full-resolution pixels. ``render_scale``
    is the number of working-resolution pixels per full-resolution pixel.
    Below full resolution each line carries the light that the
    full-resolution line contributes to the same area, and where spikes of
    different stars overlap, part of the dimmer spike's light is added back
    (see ``preview_overlap_gain``). A reduced preview therefore matches the
    full-resolution result averaged down to the preview size.
    """
    height, image_width, channels = shape
    canvas = np.zeros(shape, dtype=np.float32)
    if not emitters:
        return canvas
    render_scale = max(float(render_scale), 1e-6)
    length = max(float(length), 2.0)
    width = max(float(width), 0.0)
    if arms is None:
        arms = spike_pattern_arms("4")
    arm_count = arms.directions.size
    base_angle = np.deg2rad(float(angle_degrees))
    fringes = float(np.clip(fringes, 0.0, 1.0))

    # Per-star arm length scale and color.
    center_y = np.array([emitter[0] for emitter in emitters], dtype=np.float64)
    center_x = np.array([emitter[1] for emitter in emitters], dtype=np.float64)
    sizes = np.clip(
        np.array([emitter[4] for emitter in emitters], dtype=np.float64), 0.0, 1.0
    )
    selection = np.clip(
        np.array([emitter[5] for emitter in emitters], dtype=np.float64),
        0.0,
        1.0,
    )
    emitter_scale = sizes * np.power(selection, 0.35)
    if channels == 1:
        colors = np.array([[emitter[2]] for emitter in emitters], dtype=np.float32)
    else:
        colors = np.array(
            [np.asarray(emitter[3][:channels]) for emitter in emitters],
            dtype=np.float32,
        )
    colors *= spike_width_gain(width)

    # One entry per arm. Lengths are clamped in full-resolution pixels, then
    # converted to the working resolution.
    arm_angles = base_angle + arms.directions
    arm_star = np.repeat(np.arange(len(emitters)), arm_count)
    arm_theta = np.tile(arm_angles, len(emitters))
    arm_length = (
        np.maximum(
            2.0, length * np.tile(arms.length_ratios, len(emitters)) * emitter_scale[arm_star]
        )
        * render_scale
    )
    if fringes > 0.0:
        # Each channel's arms end at their own length; pixels are gathered
        # out to the longest.
        channel_scales = fringe_scales(fringes, channels)
        channel_gain = (1.0 / channel_scales).astype(np.float32)
        depths = fringe_depths(
            fringes, fringe_spacing, width, render_scale, arm_angles, channel_scales
        ).astype(np.float32)
        # Bead phase per working pixel along the arm, per channel.
        bead_steps = (
            2.0 * np.pi / (max(float(fringe_spacing), 1e-3) * render_scale * channel_scales)
        ).astype(np.float32)
        gathered_length = arm_length * float(channel_scales.max())
    else:
        gathered_length = arm_length
    arm_y = center_y[arm_star]
    arm_x = center_x[arm_star]
    along_x = np.cos(arm_theta)
    along_y = -np.sin(arm_theta)  # rows run top-down: angles turn counter-clockwise

    # A full-resolution line is one full-resolution pixel wide; its width
    # setting is a fixed optical blur, entirely independent of star size.
    # A pixel's footprint across a line depends on the line's angle, so each
    # arm direction gets its own cross profile. All stars share the same arm
    # directions; the profiles share one offset grid, sized for the widest.
    line_width = render_scale
    sigma = width * render_scale
    half_width = max(
        spike_cross_extent(line_width, sigma, theta) for theta in arm_angles
    )
    cross_rows = []
    for theta in arm_angles:
        cross_offsets, cross_values = spike_cross_profile(
            line_width, sigma, theta, extent=half_width
        )
        cross_rows.append(cross_values)
    # Lookup tables indexed by rounding, one row per arm direction (arm index
    # modulo arm_count); the trailing zero entry of each row covers
    # everything past the end of the profile or the arm tip.
    cross_table = np.pad(np.array(cross_rows), ((0, 0), (0, 1))).astype(np.float32)
    cross_stride = cross_table.shape[1]
    cross_flat = cross_table.reshape(-1)
    cross_steps_per_pixel = np.float32(
        (cross_offsets.size - 1) / max(half_width, 1e-6)
    )
    falloff_table = spike_falloff_table()
    falloff_last = falloff_table.size - 1
    # Each arm begins with a rounded cap behind the center, shaped like its
    # cross-section, so the arms join in a round junction the width of a
    # single line.
    along_start = -half_width

    # Reduced previews add back part of the light dropped where spikes
    # overlap. Within junction_radius of a star's center its own arms keep
    # taking the brighter value, so the junction stays as bright as a single
    # arm.
    overlap_gain = preview_overlap_gain(
        render_scale, width, arm_angles, cross_offsets, cross_rows
    )
    if overlap_gain > 0.0:
        # Measured with full-resolution lines: beyond it a star's own arms
        # are separate at full resolution, so where the wider preview lines
        # overlap, their light adds up in the full-resolution result.
        arm_spacing = smallest_arm_gap(arms.directions)
        full_half_width = render_scale * max(
            spike_cross_extent(1.0, width, theta) for theta in arm_angles
        )
        junction_radius = 2.0 * full_half_width / np.sin(min(arm_spacing, 0.5 * np.pi))
        pixel_count = height * image_width
        overlap_light = np.zeros((pixel_count, channels), dtype=np.float32)

    # Rasterize in batches of whole arms with bounded pixel counts.
    arm_area = (gathered_length - along_start + 2.0) * (2.0 * half_width + 2.0)
    batch_of_arm = (np.cumsum(arm_area) // SPIKE_BATCH_PIXELS).astype(np.intp)
    batch_bounds = np.flatnonzero(np.diff(batch_of_arm)) + 1
    canvas_values = canvas.reshape(-1)
    for batch in np.split(np.arange(arm_star.size), batch_bounds):
        arm, pixel_index, along, across = strip_pixels(
            arm_y[batch],
            arm_x[batch],
            along_x[batch],
            along_y[batch],
            along_start,
            gathered_length[batch],
            half_width,
            (height, image_width),
        )
        if arm.size == 0:
            continue
        # Start of each pixel's cross profile row in the flattened table.
        profile_start = batch[arm] % arm_count
        profile_start *= cross_stride
        across *= cross_steps_per_pixel
        across += 0.5
        cross_index = np.minimum(across, cross_stride - 1).astype(np.intp)
        level = cross_flat[profile_start + cross_index]
        # Rounded cap: behind the center, light falls off with distance the
        # same way it does across the line.
        behind = np.flatnonzero(along < 0.0)
        cap_start = profile_start[behind]
        cap_index = np.minimum(
            -along[behind] * cross_steps_per_pixel + 0.5, cross_stride - 1
        ).astype(np.intp)
        level[behind] *= cross_flat[cap_start + cap_index] / np.maximum(
            cross_flat[cap_start], np.float32(1e-12)
        )
        if overlap_gain > 0.0:
            beyond_junction = along >= junction_radius
        star_color = colors[arm_star[batch][arm]]
        # Fraction of the arm length, in falloff table steps; the cap uses
        # the center value.
        falloff_steps = (SPIKE_FALLOFF_STEPS / arm_length[batch]).astype(np.float32)
        if fringes > 0.0:
            channel_levels = fringe_channel_levels(
                level,
                along,
                falloff_steps[arm],
                falloff_table,
                channel_scales,
                channel_gain,
                depths[profile_start // cross_stride],
                bead_steps,
            )
        else:
            along *= falloff_steps[arm]
            np.maximum(along, 0.0, out=along)
            along += 0.5
            falloff_index = np.minimum(along, falloff_last).astype(np.intp)
            level *= falloff_table[falloff_index]
            channel_levels = [level] * channels
        if overlap_gain > 0.0:
            # Total light per pixel from arm sections beyond their star's
            # junction.
            for channel in range(channels):
                overlap_level = np.where(
                    beyond_junction, channel_levels[channel], np.float32(0.0)
                )
                overlap_light[:, channel] += np.bincount(
                    pixel_index,
                    weights=overlap_level * star_color[:, channel],
                    minlength=pixel_count,
                )
        pixel_index *= channels
        for channel in range(channels):
            np.maximum.at(
                canvas_values,
                pixel_index + channel,
                channel_levels[channel] * star_color[:, channel],
            )

    if overlap_gain > 0.0:
        # Brightest value plus the gain times the overlapping light it left
        # out.
        brightest = canvas.reshape(pixel_count, channels)
        overlap_light -= brightest
        np.maximum(overlap_light, 0.0, out=overlap_light)
        brightest += np.float32(overlap_gain) * overlap_light
    return np.clip(canvas, 0.0, 1.0)


def render_spikes(
    base_rgb: np.ndarray,
    stars: DetectedStars | CatalogStars,
    weights: np.ndarray,
    strength: float,
    length: float,
    width: float,
    angle: float,
    pattern: str = "4",
    secondary_length_ratio: float = 1.0,
    render_scale: float = 1.0,
    blocked_mask: np.ndarray | None = None,
    fringes: float = 0.0,
    fringe_spacing: float = DEFAULT_SETTINGS["fringe_spacing"],
    sizing: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Screen-blend star spikes onto ``base_rgb`` for the stars that
    ``weights``, from ``stars.selection_weights``, selects. Returns the result
    and the per-pixel star selection weight, which the preview uses to
    highlight selected stars.

    ``pattern`` is a key of SPIKE_PATTERNS, with its secondary arms at
    ``secondary_length_ratio``. ``length``, ``width`` and ``fringe_spacing``
    are in full-resolution pixels; ``render_scale`` is the number of
    working-resolution pixels per full-resolution pixel. ``fringes`` (0–1)
    adds diffraction fringes. ``sizing`` holds keyword arguments for
    ``stars.emitters``, such as a catalog's ``length_exponent``. Where
    ``blocked_mask`` is 1.0 the image is returned unchanged, and stars whose
    center is blocked get no spikes.
    """
    emitters = stars.emitters(weights, base_rgb.shape[:2], **(sizing or {}))
    selection_weight = stars.pixel_selection(weights, base_rgb.shape[:2])
    if blocked_mask is not None:
        allowed = 1.0 - np.clip(blocked_mask, 0.0, 1.0)
        selection_weight *= allowed
        emitters = [
            emitter
            for emitter in emitters
            if allowed[
                int(np.clip(round(emitter[0]), 0, allowed.shape[0] - 1)),
                int(np.clip(round(emitter[1]), 0, allowed.shape[1] - 1)),
            ]
            > 0.5
        ]
    if not emitters:
        return base_rgb.copy(), selection_weight
    spike_rgb = draw_point_emitter_spikes(
        base_rgb.shape,
        emitters,
        length,
        width,
        angle,
        arms=spike_pattern_arms(pattern, secondary_length_ratio),
        render_scale=render_scale,
        fringes=fringes,
        fringe_spacing=fringe_spacing,
    )
    spike_rgb = np.clip(spike_rgb * strength, 0.0, 1.0)

    # Screen blend, 1 - (1 - base) * (1 - spikes), in the equivalent form
    # base + spikes * (1 - base), which returns base exactly where there are
    # no spikes.
    result = base_rgb + spike_rgb * (1.0 - base_rgb)
    # Protect only the exact center pixel. The spike lines still run underneath
    # and visibly meet the stellar core without creating a large artificial gap.
    for cy, cx, *_rest in emitters:
        iy = int(np.clip(round(cy), 0, result.shape[0] - 1))
        ix = int(np.clip(round(cx), 0, result.shape[1] - 1))
        result[iy, ix] = base_rgb[iy, ix]
    if blocked_mask is not None:
        blocked = np.clip(blocked_mask, 0.0, 1.0)[..., None]
        result = result * (1.0 - blocked) + base_rgb * blocked
    return np.clip(result, 0.0, 1.0), selection_weight


@dataclass(frozen=True)
class MaskStroke:
    """One mask edit, stored in full-resolution pixel coordinates."""

    kind: str  # "lasso" (filled polygon) or "brush" (round-capped polyline)
    points: tuple[tuple[float, float], ...]
    erase: bool = False
    diameter: float = 0.0  # brush diameter in full-resolution pixels


def rasterize_mask(
    strokes: tuple[MaskStroke, ...],
    shape: tuple[int, int],
    scale: float,
) -> np.ndarray | None:
    """
    Replay mask strokes in order at the requested resolution and return the
    painted area (1.0 = painted), or None when there are no strokes.

    Strokes are stored in full-resolution coordinates and re-rendered on
    demand, which avoids the drift of resampling a bitmap mask and gives an
    exact mask for the full-resolution push.
    """
    if not strokes:
        return None
    height, width = shape
    image = QImage(width, height, QImage.Format.Format_Grayscale8)
    image.fill(0)
    painter = QPainter(image)
    for stroke in strokes:
        value = QColor(0, 0, 0) if stroke.erase else QColor(255, 255, 255)
        points = [QPointF(x * scale, y * scale) for x, y in stroke.points]
        if not points:
            continue
        if stroke.kind == "lasso":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(value)
            painter.drawPolygon(QPolygonF(points))
            continue
        brush_width = max(stroke.diameter * scale, 1.0)
        if len(points) == 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(value)
            painter.drawEllipse(points[0], brush_width / 2.0, brush_width / 2.0)
        else:
            painter.setPen(
                QPen(
                    value,
                    brush_width,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygonF(points))
    painter.end()

    ptr = image.bits()
    ptr.setsize(image.sizeInBytes())
    raster = np.frombuffer(ptr, dtype=np.uint8).reshape(
        height, image.bytesPerLine()
    )[:, :width].copy()
    return (raster > 127).astype(np.float32)


def settings_store() -> QSettings:
    """
    The INI file holding the last-used settings. When it doesn't exist yet,
    settings saved under the previous name are copied into it.
    """
    store = QSettings(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        SETTINGS_ORGANIZATION,
        SETTINGS_APPLICATION,
    )
    if not os.path.exists(store.fileName()):
        previous = QSettings(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            PREVIOUS_SETTINGS_ORGANIZATION,
            SETTINGS_APPLICATION,
        )
        if os.path.exists(previous.fileName()):
            for key in previous.allKeys():
                store.setValue(key, previous.value(key))
            store.sync()
    return store


def load_settings(store: QSettings) -> dict:
    """
    Saved settings merged over DEFAULT_SETTINGS. A missing or unreadable
    value, or a choice that is not offered, uses its default. Numeric values
    are kept as saved; the controls clamp them to their ranges.
    """
    settings = dict(DEFAULT_SETTINGS)
    # Settings saved before patterns were added have a spike count instead.
    if not store.contains("spike_pattern") and store.contains("spike_count"):
        settings["spike_pattern"] = str(store.value("spike_count")).strip()
    for key, default in DEFAULT_SETTINGS.items():
        if not store.contains(key):
            continue
        raw = store.value(key)
        try:
            if isinstance(default, bool):
                value = str(raw).strip().lower() in ("true", "1", "yes")
            elif isinstance(default, int):
                value = int(raw)
            elif isinstance(default, float):
                value = float(raw)
                if not np.isfinite(value):
                    continue
            else:
                value = str(raw)
        except (TypeError, ValueError):
            continue
        settings[key] = value
    choices = {
        "star_source": STAR_SOURCES,
        "spike_pattern": tuple(key for key, _label in SPIKE_PATTERNS),
        "preview_resolution": tuple(side for _label, side in PREVIEW_RESOLUTIONS),
        "mask_mode": MASK_MODES,
    }
    for key, allowed in choices.items():
        if settings[key] not in allowed:
            settings[key] = DEFAULT_SETTINGS[key]
    return settings


def save_settings(store: QSettings, settings: dict) -> bool:
    """Write ``settings`` to the INI file; returns whether the write succeeded."""
    for key in DEFAULT_SETTINGS:
        store.setValue(key, settings[key])
    store.sync()
    return store.status() == QSettings.Status.NoError


def resize_preview(rgb: np.ndarray, max_side: int = PREVIEW_MAX) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return rgb.copy()
    return ndi.zoom(rgb, (scale, scale, 1), order=1, prefilter=False)


# Blue tint marking areas where spikes are blocked by the mask.
MASK_OVERLAY_RGB = (45, 135, 255)
MASK_OVERLAY_ALPHA = 105


def to_qimage(rgb: np.ndarray) -> QImage:
    """
    Convert a 0..1 float image to a 32-bit RGB QImage, the format Qt draws
    fastest with scaling transforms.
    """
    rgb8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    if rgb8.shape[2] == 1:
        red = green = blue = rgb8[..., 0].astype(np.uint32)
    else:
        red, green, blue = (rgb8[..., c].astype(np.uint32) for c in range(3))
    packed = np.ascontiguousarray(
        np.uint32(0xFF000000) | (red << 16) | (green << 8) | blue
    )
    height, width = packed.shape
    return QImage(
        packed.data, width, height, 4 * width, QImage.Format.Format_RGB32
    ).copy()


def mask_overlay_image(mask: np.ndarray) -> QImage:
    """Premultiplied ARGB overlay tinting blocked areas (mask 1.0) blue."""
    alpha = np.rint(np.clip(mask, 0.0, 1.0) * MASK_OVERLAY_ALPHA).astype(np.uint8)
    levels = np.arange(256, dtype=np.uint32)
    red, green, blue = (np.uint32(c) for c in MASK_OVERLAY_RGB)
    # Premultiplied format: color channels are scaled by alpha.
    lookup = (
        (levels << 24)
        | (((red * levels + 127) // 255) << 16)
        | (((green * levels + 127) // 255) << 8)
        | ((blue * levels + 127) // 255)
    )
    packed = np.ascontiguousarray(lookup[alpha])
    height, width = packed.shape
    return QImage(
        packed.data,
        width,
        height,
        4 * width,
        QImage.Format.Format_ARGB32_Premultiplied,
    ).copy()


class SpikeWorker(QThread):
    """
    Runs render_spikes off the GUI thread.

    Preview requests coalesce: only the most recently submitted preview is
    computed, so dragging a slider never queues up a backlog. A pending push
    always takes priority over a pending preview.

    Each star source, catalog stars or stars detected in the image, is built
    on this thread the first time it is needed and reused for every later
    job. sirilpy serializes its requests, so the catalog can be loaded here.
    """

    preview_done = pyqtSignal(int, object, object)
    preview_failed = pyqtSignal(int, str)
    push_done = pyqtSignal(object)
    push_failed = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    # Stars selected for a finished preview: job id, count.
    selection_counted = pyqtSignal(int, int)
    # Catalog brightness can't be used; the message says why.
    catalog_unavailable = pyqtSignal(str)
    # Catalog stars loaded; whether they line up only in the flipped frame.
    catalog_loaded = pyqtSignal(bool)

    def __init__(self, full_rgb: np.ndarray, siril, parent=None):
        super().__init__(parent)
        self._full_rgb = full_rgb
        self._siril = siril
        self._star_sources: dict[str, DetectedStars | CatalogStars] = {}
        self._catalog_error: str | None = None
        self._condition = threading.Condition()
        self._preview_job: tuple[int, dict] | None = None
        self._push_job: dict | None = None
        self._stopping = False

    def _stars(self, star_source: str) -> DetectedStars | CatalogStars:
        stars = self._star_sources.get(star_source)
        if stars is None:
            if star_source == "catalog":
                stars = self._load_catalog_stars()
                self.catalog_loaded.emit(stars.flipped)
            else:
                self.status_changed.emit(
                    "Detecting stars on the full-resolution image…"
                )
                try:
                    stars = DetectedStars(self._full_rgb)
                finally:
                    self.status_changed.emit("")
            self._star_sources[star_source] = stars
        return stars

    def forget_catalog(self) -> None:
        """Load the catalog stars again when next used: the plate solution changed."""
        with self._condition:
            self._star_sources.pop("catalog", None)
            self._catalog_error = None

    def _load_catalog_stars(self) -> CatalogStars:
        """Catalog stars. A failure is kept, so later jobs fail at once."""
        if self._catalog_error is not None:
            raise CatalogUnavailable(self._catalog_error)
        self.status_changed.emit("Loading stars from the catalog…")
        try:
            x, y, magnitudes = catalog_star_positions(
                self._siril, CATALOG_DEPTH, self._full_rgb.shape[:2]
            )
            return CatalogStars(self._full_rgb, x, y, magnitudes)
        except Exception as exc:
            self._catalog_error = (
                str(exc)
                if isinstance(exc, CatalogUnavailable)
                else f"Loading the catalog stars failed ({exc})."
            )
            raise CatalogUnavailable(self._catalog_error) from exc
        finally:
            self.status_changed.emit("")

    def _render(self, job: dict) -> tuple[np.ndarray, np.ndarray, int]:
        """The result, the selection map and the number of selected stars."""
        job = dict(job)
        stars = self._stars(job.pop("star_source"))
        weights = stars.selection_weights(**job.pop("selection"))
        result, selection = render_spikes(stars=stars, weights=weights, **job)
        return result, selection, int(np.count_nonzero(weights > SELECTION_EPSILON))

    def submit_preview(self, job_id: int, kwargs: dict) -> None:
        with self._condition:
            self._preview_job = (job_id, kwargs)
            self._condition.notify_all()

    def submit_push(self, kwargs: dict) -> None:
        with self._condition:
            self._push_job = kwargs
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self.wait()

    def run(self) -> None:
        while True:
            with self._condition:
                while not (
                    self._preview_job or self._push_job or self._stopping
                ):
                    self._condition.wait()
                if self._stopping:
                    return
                push_job = self._push_job
                self._push_job = None
                preview_job = None
                if push_job is None:
                    preview_job = self._preview_job
                    self._preview_job = None

            if push_job is not None:
                try:
                    result, _selection, _count = self._render(push_job)
                except CatalogUnavailable as exc:
                    self.catalog_unavailable.emit(str(exc))
                    self.push_failed.emit(str(exc))
                except Exception as exc:
                    self.push_failed.emit(str(exc))
                else:
                    self.push_done.emit(result)
            else:
                job_id, kwargs = preview_job
                try:
                    result, selection, count = self._render(kwargs)
                except CatalogUnavailable as exc:
                    # The window switches to Size in image, which requests a
                    # new preview.
                    self.catalog_unavailable.emit(str(exc))
                except Exception as exc:
                    self.preview_failed.emit(job_id, str(exc))
                else:
                    self.selection_counted.emit(job_id, count)
                    self.preview_done.emit(job_id, result, selection)


# Tooltip text wraps at this many characters per line.
TOOLTIP_WRAP_CHARACTERS = 60


def wrap_tooltip(text: str, width: int = TOOLTIP_WRAP_CHARACTERS) -> str:
    """
    ``text`` with each line wrapped at ``width`` characters. Line breaks in
    the text are kept, so lists and separate paragraphs stay as written.
    """
    return "\n".join(
        textwrap.fill(line, width, break_long_words=False, break_on_hyphens=False)
        if line.strip()
        else line
        for line in text.split("\n")
    )


class NumericControl(QWidget):
    """
    Slider plus an editable value box with native up/down step buttons.
    Double-clicking the slider sets the reset value: the initial value until
    setResetValue changes it.
    """

    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        minimum: float,
        maximum: float,
        step: float,
        value: float,
        decimals: int = 2,
        suffix: str = "",
    ):
        super().__init__()
        self.scale = 10 ** int(decimals)
        self.reset_value = float(value)
        self._description = ""
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.installEventFilter(self)
        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(94)
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setSuffix(suffix)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)

        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.setValue(value)
        self._update_tooltips()

    def setRange(self, minimum: float, maximum: float) -> None:
        self.spin.setRange(minimum, maximum)
        self.slider.setRange(
            int(round(minimum * self.scale)),
            int(round(maximum * self.scale)),
        )

    def setSingleStep(self, step: float) -> None:
        self.spin.setSingleStep(step)
        self.slider.setSingleStep(max(1, int(round(step * self.scale))))
        self.slider.setPageStep(max(1, int(round(step * self.scale * 5))))

    def setSuffix(self, suffix: str) -> None:
        self.spin.setSuffix(suffix)

    def setToolTip(self, text: str) -> None:
        """
        Show ``text`` on the slider and the value box. The slider's tooltip
        also explains how to reset it.
        """
        self._description = text
        self._update_tooltips()

    def setResetValue(self, value: float) -> None:
        """Set the value a double-click on the slider restores, within range."""
        self.reset_value = min(max(float(value), self.spin.minimum()), self.spin.maximum())
        self._update_tooltips()

    def _update_tooltips(self) -> None:
        # A non-breaking space keeps the value and its unit on one line.
        reset_text = (
            self.spin.textFromValue(self.reset_value) + self.spin.suffix()
        ).replace(" ", "\u00a0")
        reset_hint = f"Double-click the slider to reset it to the saved value, {reset_text}."
        super().setToolTip(self._description)
        self.spin.setToolTip(self._description)
        self.slider.setToolTip(
            f"{self._description}\n\n{reset_hint}" if self._description else reset_hint
        )

    def setValue(self, value: float) -> None:
        self.spin.setValue(value)
        self.slider.setValue(int(round(value * self.scale)))

    def value(self) -> float:
        return float(self.spin.value())

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.slider
            and event.type() == QEvent.Type.MouseButtonDblClick
        ):
            self.setValue(self.reset_value)
            return True
        return super().eventFilter(watched, event)

    def _from_slider(self, value: int) -> None:
        numeric = value / self.scale
        self.spin.blockSignals(True)
        self.spin.setValue(numeric)
        self.spin.blockSignals(False)
        self.valueChanged.emit(float(numeric))

    def _from_spin(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(value * self.scale)))
        self.slider.blockSignals(False)
        self.valueChanged.emit(float(value))


def secondary_text_color(palette: QPalette) -> QColor:
    """
    Dimmed color for secondary text: the theme's window text, as drawn on the
    window background, moved 35% of the way toward that background. It
    stays readable in light and dark themes.
    """
    window = palette.color(QPalette.ColorRole.Window)
    text = palette.color(QPalette.ColorRole.WindowText)
    opacity = text.alphaF()

    def channel(text_value: int, window_value: int) -> int:
        drawn = opacity * text_value + (1.0 - opacity) * window_value
        return int(round(0.65 * drawn + 0.35 * window_value))

    return QColor(
        channel(text.red(), window.red()),
        channel(text.green(), window.green()),
        channel(text.blue(), window.blue()),
    )


class SecondaryLabel(QLabel):
    """Label in the secondary text color, updated when the theme changes."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self._apply_color()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
            QEvent.Type.StyleChange,
        ):
            self._apply_color()

    def _apply_color(self) -> None:
        # Derived from the application palette, not this label's own, so
        # setting the color does not feed back into the next update.
        color = secondary_text_color(QApplication.palette(self))
        palette = self.palette()
        if palette.color(QPalette.ColorRole.WindowText) != color:
            palette.setColor(QPalette.ColorRole.WindowText, color)
            self.setPalette(palette)


class CollapsibleSection(QWidget):
    """
    Titled control group whose contents can be hidden by clicking its title.
    The header can also hold extra widgets, such as an enable checkbox, that
    stay visible while the section is collapsed.
    """

    def __init__(self, title: str, tooltip: str, expanded: bool = True):
        super().__init__()
        self.toggle_button = QToolButton()
        self.toggle_button.setText(title)
        self.toggle_button.setToolTip(tooltip)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.toggle_button.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; padding: 2px; }"
        )

        self.header_layout = QHBoxLayout()
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.addWidget(self.toggle_button)
        self.header_layout.addStretch(1)

        self.content = QFrame()
        self.content.setObjectName("sectionContent")
        self.content.setStyleSheet(
            "QFrame#sectionContent { border: 1px solid palette(mid); "
            "border-radius: 6px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(self.header_layout)
        layout.addWidget(self.content)

        self.toggle_button.toggled.connect(self._show_expanded)
        self.toggle_button.setChecked(expanded)
        self._show_expanded(expanded)

    def set_content_layout(self, layout) -> None:
        self.content.setLayout(layout)

    def add_header_widget(self, widget: QWidget) -> None:
        self.header_layout.addWidget(widget)

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_button.isChecked()

    def _show_expanded(self, expanded: bool) -> None:
        self.toggle_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.content.setVisible(expanded)
        # Layouts cache each widget's size; refresh them so the new size
        # takes effect even before the window is first shown.
        self.content.updateGeometry()
        self.updateGeometry()


class PreviewCanvas(QWidget):
    """
    The viewer's drawing surface. It fills the viewer, paints only the
    exposed area, and leaves all mouse input to the viewer's event filter.
    """

    def __init__(self, viewer: ZoomPreview):
        super().__init__(viewer)
        self._viewer = viewer
        # Every exposed pixel is painted, so Qt can skip erasing first.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMouseTracking(True)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            self._viewer.paint_view(painter, event.rect())
        finally:
            painter.end()


class ZoomPreview(QWidget):
    """
    Image viewer with wheel zoom, panning and mask editing tools.

    The view is a zoom factor and an offset, the position of the image's
    top-left corner in the view, both kept in floating point. There are no
    scroll bars. Wheel zoom keeps the image point under the pointer fixed,
    and panning can move the image until its edge reaches the middle of the
    view.

    Tools: "pan" (left-drag pans), "lasso" (drag a closed region) and
    "brush" (paint with a round brush). Middle-drag, or left-drag with the
    pan key held (Command on macOS, Ctrl elsewhere), pans with any tool, and
    a left double-click fits the image to the viewer with any tool; a dot the
    brush painted on the double-click's first click is withdrawn through
    ``stroke_withdrawn_callback()``. Finished strokes are reported in
    preview-pixel coordinates through
    ``stroke_committed_callback(kind, points, erase)``; the window owns the
    mask and hands back the blocked-spikes mask for display.

    Rendering never builds an enlarged copy of the image. At zoom >= 1 the
    visible area is drawn straight from the preview image. Below zoom 1 the
    image is area-averaged down to the zoomed size, so faint stars and thin
    spikes keep their brightness, and cached until the zoom changes. The mask
    overlay is a separate layer rebuilt only when the mask changes.
    In-progress strokes and the brush cursor repaint only the area they
    touch.
    """

    BACKGROUND = QColor(17, 17, 17)
    LASSO_COLOR = QColor(70, 170, 255)
    ERASE_COLOR = QColor(255, 150, 60)
    # Zoom limits, in screen pixels per preview pixel.
    MIN_ZOOM = 0.1
    MAX_ZOOM = 12.0
    # Held, left-drag pans with any tool. Qt reports the Command key on macOS
    # as the Control modifier, so this is Command on macOS and Ctrl elsewhere.
    PAN_MODIFIER = Qt.KeyboardModifier.ControlModifier

    def __init__(self):
        super().__init__()
        self._view = PreviewCanvas(self)
        self._view.installEventFilter(self)
        self.setMinimumSize(600, 500)
        self.source_image = QImage()
        # Area-averaged source at the current zoom, for zoom < 1, keyed by
        # its size.
        self._zoomed_out: tuple[tuple[int, int], QImage] | None = None
        # Mask overlay layer at the preview resolution.
        self._overlay: QImage | None = None
        self.zoom = 1.0
        # View position of the image's top-left corner.
        self.offset = QPointF(0.0, 0.0)
        self.fit_mode = True
        self.dragging = False
        self._drag_start = QPointF()
        self._offset_start = QPointF()
        self.tool = "pan"
        self.erase_mode = False
        # In include mode painted areas allow spikes; this only changes how
        # in-progress brush strokes are drawn.
        self.include_mode = False
        self.brush_diameter = 20.0  # preview pixels
        # Display-only blocked-spikes mask at the preview resolution.
        self.blocked_mask: np.ndarray | None = None
        self.mask_visible = False
        self.stroke_committed_callback = None
        # Called to withdraw the brush dot committed by the first click of a
        # double-click, which fits the image instead of painting.
        self.stroke_withdrawn_callback = None
        self._click_dot_committed = False
        self._stroke_active = False
        self._stroke_erase = False
        self._stroke_points: list[QPointF] = []  # preview pixel coordinates
        # Zoomed image coordinates: preview pixels times the zoom, drawn with
        # the painter moved to the offset.
        self._stroke_outline: QPainterPath | None = None
        self._hover: QPointF | None = None  # brush cursor, view coordinates
        self._hover_erase = False
        # Last mouse position over the view, or None while the mouse is
        # elsewhere.
        self._pointer: QPointF | None = None
        self._pan_key_held = False
        self._update_pointer_feedback()

    def viewport(self) -> QWidget:
        """The widget that shows the image and receives mouse input."""
        return self._view

    # ----- state setters -------------------------------------------------

    def set_source_image(self, image: QImage) -> None:
        """
        Show ``image``. An image of a different size is the same picture at
        another preview resolution: when zoomed in or out, the view keeps
        its magnification and the point at its center, within the zoom
        limits. When fitted, the new image is fitted. The brush size and any
        stroke in progress are rescaled to the new image's pixels.
        """
        previous = self.source_image
        resized = (
            not previous.isNull()
            and not image.isNull()
            and previous.size() != image.size()
        )
        keep_view = resized and not self.fit_mode
        if keep_view:
            center = self._view_center()
            image_center = self.image_point(center)
            fraction = (
                image_center.x() / previous.width(),
                image_center.y() / previous.height(),
            )
        if resized:
            ratio = image.width() / previous.width()
            self._stroke_points = [
                QPointF(point.x() * ratio, point.y() * ratio)
                for point in self._stroke_points
            ]
            self.brush_diameter = max(self.brush_diameter * ratio, 0.5)
        self.source_image = image
        self._zoomed_out = None
        # A mask computed for a new preview resolution waits for the matching
        # source image before it can be shown.
        if self._overlay is None or self._overlay.size() != image.size():
            self._rebuild_overlay()
        if keep_view:
            zoom = float(
                np.clip(
                    self.zoom * previous.width() / image.width(),
                    self.MIN_ZOOM,
                    self.MAX_ZOOM,
                )
            )
            self._place(
                zoom,
                QPointF(fraction[0] * image.width(), fraction[1] * image.height()),
                center,
            )
        elif self.fit_mode:
            self._apply_fit()
        self._view_changed()

    def set_tool(self, tool: str) -> None:
        self._cancel_stroke()
        self._click_dot_committed = False
        self.tool = tool
        self._update_pointer_feedback()

    def set_pan_key_held(self, held: bool) -> None:
        """
        Track the pan key. While it is held, a left-drag pans with any tool
        and the cursor shows the pan hand instead of the lasso or brush.
        """
        held = bool(held)
        if held != self._pan_key_held:
            self._pan_key_held = held
            self._update_pointer_feedback()

    def set_erase_mode(self, erase: bool) -> None:
        self.erase_mode = bool(erase)
        self._hover_erase = self.erase_mode
        self._set_hover(self._hover)

    def set_include_mode(self, include: bool) -> None:
        self.include_mode = bool(include)

    def set_brush_diameter(self, diameter: float) -> None:
        """Brush diameter in preview pixels."""
        hover = self._hover
        self._set_hover(None)
        self.brush_diameter = max(float(diameter), 0.5)
        self._set_hover(hover)

    def set_blocked_mask(self, mask: np.ndarray | None) -> None:
        self.blocked_mask = mask
        self._rebuild_overlay()
        self._view.update()

    def set_mask_visible(self, visible: bool) -> None:
        self.mask_visible = bool(visible)
        self._rebuild_overlay()
        self._view.update()

    def fit_to_viewer(self) -> None:
        self.fit_mode = True
        self._apply_fit()
        self._view_changed()

    def set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        """
        Zoom to ``zoom``, within the zoom limits, keeping the image point at
        view position ``anchor`` (the view center by default) where it is.
        Over the background the nearest image point is kept instead, so the
        image never zooms away out of view.
        """
        if self.source_image.isNull():
            return
        anchor = self._view_center() if anchor is None else QPointF(anchor)
        image_anchor = self.source_point(anchor)
        view_anchor = self.view_point(image_anchor)
        self.fit_mode = False
        self._place(
            float(np.clip(zoom, self.MIN_ZOOM, self.MAX_ZOOM)),
            image_anchor,
            view_anchor,
        )
        self._view_changed()

    def _rebuild_overlay(self) -> None:
        mask = self.blocked_mask
        if (
            mask is None
            or not self.mask_visible
            or self.source_image.isNull()
            or mask.shape != (self.source_image.height(), self.source_image.width())
        ):
            self._overlay = None
        else:
            self._overlay = mask_overlay_image(mask)

    # ----- view geometry ---------------------------------------------------

    def _view_center(self) -> QPointF:
        return QPointF(self._view.width() / 2.0, self._view.height() / 2.0)

    def _place(self, zoom: float, image_point: QPointF, view_point: QPointF) -> None:
        """Set the zoom and put ``image_point`` at view position ``view_point``."""
        self.zoom = zoom
        self.offset = QPointF(
            view_point.x() - image_point.x() * zoom,
            view_point.y() - image_point.y() * zoom,
        )

    def _apply_fit(self) -> None:
        """Zoom to show the whole image, centered."""
        if self.source_image.isNull():
            return
        width, height = self._view.width(), self._view.height()
        image_width, image_height = self.source_image.width(), self.source_image.height()
        self.zoom = max(min(width / image_width, height / image_height), 1e-6)
        self.offset = QPointF(
            (width - image_width * self.zoom) / 2.0,
            (height - image_height * self.zoom) / 2.0,
        )

    def _clamped_offset(self, offset: QPointF) -> QPointF:
        """
        Limit panning so the image still covers the middle of the view. An
        offset outside that range, which zooming near the edge of the view
        can leave, stays allowed for the drag that starts from it.
        """
        limited = []
        for value, start, view_extent, image_extent in (
            (
                offset.x(),
                self._offset_start.x(),
                self._view.width(),
                self.source_image.width() * self.zoom,
            ),
            (
                offset.y(),
                self._offset_start.y(),
                self._view.height(),
                self.source_image.height() * self.zoom,
            ),
        ):
            middle = view_extent / 2.0
            low = min(middle - image_extent, start)
            high = max(middle, start)
            limited.append(float(np.clip(value, low, high)))
        return QPointF(*limited)

    def _view_changed(self) -> None:
        """Rebuild zoom-dependent drawing state and repaint the view."""
        if self._stroke_active and self.tool == "brush":
            self._rebuild_stroke_outline()
        self._view.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        old_center = self._view_center()
        self._view.setGeometry(self.rect())
        if self.fit_mode:
            self._apply_fit()
        else:
            # Keep the image point at the middle of the view in the middle.
            self.offset = self.offset + (self._view_center() - old_center)
        self._view_changed()

    # ----- coordinates ---------------------------------------------------

    def image_point(self, view_point: QPointF) -> QPointF:
        """Preview-pixel coordinates of a view position."""
        zoom = max(self.zoom, 1e-9)
        return QPointF(
            (view_point.x() - self.offset.x()) / zoom,
            (view_point.y() - self.offset.y()) / zoom,
        )

    def view_point(self, image_point: QPointF) -> QPointF:
        """View position of preview-pixel coordinates."""
        return QPointF(
            self.offset.x() + image_point.x() * self.zoom,
            self.offset.y() + image_point.y() * self.zoom,
        )

    def source_point(self, view_point: QPointF) -> QPointF:
        """Preview-pixel coordinates of a view position, limited to the image."""
        point = self.image_point(QPointF(view_point))
        return QPointF(
            float(np.clip(point.x(), 0.0, self.source_image.width())),
            float(np.clip(point.y(), 0.0, self.source_image.height())),
        )

    def _to_canvas(self, point: QPointF) -> QPointF:
        """Zoomed image coordinates, used while the painter is at the offset."""
        return QPointF(point.x() * self.zoom, point.y() * self.zoom)

    # ----- mouse handling ------------------------------------------------

    def eventFilter(self, watched, event) -> bool:
        if watched is not self._view:
            return super().eventFilter(watched, event)
        etype = event.type()
        if etype == QEvent.Type.Wheel and not self.source_image.isNull():
            steps = event.angleDelta().y() / 120.0
            if steps:
                self.set_zoom(self.zoom * (1.2 ** steps), event.position())
                return True
        elif etype == QEvent.Type.MouseButtonPress:
            button = event.button()
            self.set_pan_key_held(self._pan_key_in(event))
            if button == Qt.MouseButton.MiddleButton or (
                button == Qt.MouseButton.LeftButton
                and (self.tool == "pan" or self._pan_key_held)
            ):
                self._begin_pan(event)
                return True
            if button == Qt.MouseButton.LeftButton and self.tool in (
                "lasso",
                "brush",
            ):
                self._begin_stroke(event)
                return True
        elif etype == QEvent.Type.MouseMove:
            self._pointer = event.position()
            if self.dragging:
                self.offset = self._clamped_offset(
                    self._offset_start + (event.position() - self._drag_start)
                )
                self._view.update()
                return True
            if self._stroke_active:
                self._extend_stroke(event)
                return True
            # Key presses go to the window with focus, so a pan key pressed or
            # released over another window is only seen here.
            self.set_pan_key_held(self._pan_key_in(event))
            if self.tool == "brush" and not self._pan_key_held:
                self._hover_erase = self.erase_mode != self._alt_held(event)
                self._set_hover(event.position())
                return True
        elif etype == QEvent.Type.MouseButtonRelease:
            if self.dragging and event.button() in (
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.MiddleButton,
            ):
                self.dragging = False
                self._pan_key_held = self._pan_key_in(event)
                self._update_pointer_feedback()
                return True
            if self._stroke_active and event.button() == Qt.MouseButton.LeftButton:
                self._finish_stroke()
                self._pan_key_held = self._pan_key_in(event)
                self._update_pointer_feedback()
                return True
        elif (
            etype == QEvent.Type.MouseButtonDblClick
            and event.button() == Qt.MouseButton.LeftButton
            and not self.source_image.isNull()
        ):
            self._fit_on_double_click()
            return True
        elif etype == QEvent.Type.Leave:
            self._pointer = None
            self._set_hover(None)
        return super().eventFilter(watched, event)

    @staticmethod
    def _alt_held(event) -> bool:
        return bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)

    @classmethod
    def _pan_key_in(cls, event) -> bool:
        return bool(event.modifiers() & cls.PAN_MODIFIER)

    def _update_pointer_feedback(self) -> None:
        """
        Set the cursor and the brush outline for the current tool and state:
        a closed hand while panning, an open hand when a left-drag would pan,
        and otherwise a crosshair, with the brush outline at the pointer for
        the brush. A stroke in progress keeps its crosshair and outline even
        if the pan key is pressed.
        """
        if self.dragging:
            shape = Qt.CursorShape.ClosedHandCursor
        elif not self._stroke_active and (self.tool == "pan" or self._pan_key_held):
            shape = Qt.CursorShape.OpenHandCursor
        else:
            shape = Qt.CursorShape.CrossCursor
        self._view.setCursor(shape)

        show_brush = (
            self.tool == "brush"
            and not self.dragging
            and (self._stroke_active or not self._pan_key_held)
            and self._pointer is not None
        )
        if not show_brush:
            self._set_hover(None)
        elif self._hover is None:
            self._set_hover(QPointF(self._pointer))

    def _begin_pan(self, event) -> None:
        self.dragging = True
        self._drag_start = event.position()
        self._offset_start = QPointF(self.offset)
        self._update_pointer_feedback()

    # ----- strokes -------------------------------------------------------

    def _begin_stroke(self, event) -> None:
        if self.source_image.isNull():
            return
        # Holding Option/Alt flips between adding and erasing for this stroke.
        self._stroke_erase = self.erase_mode != self._alt_held(event)
        point = self.source_point(event.position())
        self._stroke_points = [point]
        self._stroke_active = True
        if self.tool == "brush":
            self._hover_erase = self._stroke_erase
            self._rebuild_stroke_outline()
            self._set_hover(self.view_point(point))
        self._update_segment(point, point)

    def _extend_stroke(self, event) -> None:
        point = self.source_point(event.position())
        last = self._stroke_points[-1]
        # Skip tiny moves to keep stroke paths compact: one screen pixel for
        # the lasso, a tenth of the brush width for the brush.
        min_step = 1.0
        if self.tool == "brush":
            min_step = max(1.0, 0.1 * self.brush_diameter * self.zoom)
            self._set_hover(self.view_point(point))
        moved = max(abs(point.x() - last.x()), abs(point.y() - last.y()))
        if moved * self.zoom < min_step:
            return
        self._stroke_points.append(point)
        if self.tool == "brush":
            self._rebuild_stroke_outline()
        self._update_segment(last, point)

    def _finish_stroke(self) -> None:
        kind = self.tool
        points = [(point.x(), point.y()) for point in self._stroke_points]
        erase = self._stroke_erase
        # The callback re-renders the committed mask before the in-progress
        # stroke is cleared, so the edit never flickers.
        committed = (kind == "brush" or len(points) >= 3) and (
            self.stroke_committed_callback is not None
        )
        if committed:
            self.stroke_committed_callback(kind, points, erase)
        # A brush click without movement leaves a single dot; remember it in
        # case this click turns out to be the first half of a double-click.
        # Every committed stroke overwrites this, so it always describes the
        # most recent one.
        self._click_dot_committed = committed and kind == "brush" and len(points) == 1
        self._cancel_stroke()

    def _fit_on_double_click(self) -> None:
        """
        Fit the image to the viewer. A double-click arrives after the press
        and release of its first click, and on some platforms after a second
        press too, so discard whatever those clicks painted.
        """
        self._cancel_stroke()
        if self._click_dot_committed and self.stroke_withdrawn_callback is not None:
            self.stroke_withdrawn_callback()
        self._click_dot_committed = False
        self.fit_to_viewer()

    def _cancel_stroke(self) -> None:
        was_active = self._stroke_active
        self._stroke_active = False
        self._stroke_points = []
        self._stroke_outline = None
        if was_active:
            self._view.update()

    def _stroke_blocks_spikes(self) -> bool:
        # Painting blocks spikes in exclude mode; erasing blocks them in
        # include mode.
        return self._stroke_erase == self.include_mode

    def _rebuild_stroke_outline(self) -> None:
        width = max(self.brush_diameter * self.zoom, 1.0)
        points = [self._to_canvas(point) for point in self._stroke_points]
        if len(points) == 1:
            outline = QPainterPath()
            outline.addEllipse(points[0], width / 2.0, width / 2.0)
        else:
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            stroker = QPainterPathStroker()
            stroker.setWidth(width)
            stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
            stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            outline = stroker.createStroke(path)
        outline.setFillRule(Qt.FillRule.WindingFill)
        self._stroke_outline = outline

    # ----- repainting ----------------------------------------------------

    def _update_segment(self, start: QPointF, end: QPointF) -> None:
        pad = 4.0
        if self.tool == "brush":
            pad += self.brush_diameter * self.zoom / 2.0
        a = self.view_point(start)
        b = self.view_point(end)
        self._view.update(
            QRectF(
                min(a.x(), b.x()) - pad,
                min(a.y(), b.y()) - pad,
                abs(a.x() - b.x()) + 2.0 * pad,
                abs(a.y() - b.y()) + 2.0 * pad,
            ).toAlignedRect()
        )

    def _hover_rect(self, center: QPointF) -> QRect:
        radius = self.brush_diameter * self.zoom / 2.0 + 4.0
        return QRectF(
            center.x() - radius, center.y() - radius, 2.0 * radius, 2.0 * radius
        ).toAlignedRect()

    def _set_hover(self, point: QPointF | None) -> None:
        if self._hover is not None:
            self._view.update(self._hover_rect(self._hover))
        self._hover = None if point is None else QPointF(point)
        if point is not None:
            self._view.update(self._hover_rect(self._hover))

    def _zoomed_out_size(self) -> tuple[int, int]:
        return (
            max(1, int(round(self.source_image.width() * self.zoom))),
            max(1, int(round(self.source_image.height() * self.zoom))),
        )

    def _layer_scale(self) -> tuple[float, float]:
        """
        Scale from preview pixels to zoomed image coordinates. Below zoom 1
        it matches the whole-pixel size of the area-averaged image.
        """
        if self.zoom >= 1.0:
            return self.zoom, self.zoom
        width, height = self._zoomed_out_size()
        return (
            width / self.source_image.width(),
            height / self.source_image.height(),
        )

    def _draw_source(self, painter: QPainter) -> None:
        """Draw the source image, clipped to the paint area."""
        if self.zoom >= 1.0:
            self._draw_layer(painter, self.source_image)
            return
        size = self._zoomed_out_size()
        if self._zoomed_out is None or self._zoomed_out[0] != size:
            self._zoomed_out = (
                size,
                self.source_image.scaled(
                    size[0],
                    size[1],
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ),
            )
        painter.drawImage(0, 0, self._zoomed_out[1])

    def _draw_layer(self, painter: QPainter, image: QImage) -> None:
        """
        Draw a layer at the preview resolution over the whole image. The
        painter's clip limits the work to the area being repainted.
        """
        scale_x, scale_y = self._layer_scale()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.scale(
            scale_x * self.source_image.width() / max(image.width(), 1),
            scale_y * self.source_image.height() / max(image.height(), 1),
        )
        painter.drawImage(0, 0, image)
        painter.restore()

    def paint_view(self, painter: QPainter, rect: QRect) -> None:
        """
        Paint the exposed area: background, image, mask overlay, then any
        in-progress stroke and the brush cursor.
        """
        painter.fillRect(rect, self.BACKGROUND)
        if self.source_image.isNull():
            return
        painter.save()
        painter.translate(self.offset)
        self._draw_source(painter)
        if self._overlay is not None:
            self._draw_layer(painter, self._overlay)
        if (
            self._stroke_active
            and self.tool == "brush"
            and self._stroke_outline is not None
        ):
            if self.mask_visible:
                # Show the stroke's final effect: the image without the
                # overlay, re-tinted where the stroke will block spikes.
                painter.save()
                painter.setClipPath(self._stroke_outline, Qt.ClipOperation.IntersectClip)
                self._draw_source(painter)
                if self._stroke_blocks_spikes():
                    painter.fillPath(
                        self._stroke_outline,
                        QColor(*MASK_OVERLAY_RGB, MASK_OVERLAY_ALPHA),
                    )
                painter.restore()
            else:
                # With the overlay hidden, show where the brush has been in
                # the tool color, like the lasso outline.
                color = QColor(
                    self.ERASE_COLOR if self._stroke_erase else self.LASSO_COLOR
                )
                color.setAlpha(110)
                painter.fillPath(self._stroke_outline, color)
        if (
            self._stroke_active
            and self.tool == "lasso"
            and len(self._stroke_points) > 1
        ):
            color = self.ERASE_COLOR if self._stroke_erase else self.LASSO_COLOR
            painter.setPen(QPen(color, 2))
            painter.drawPolyline(
                QPolygonF([self._to_canvas(point) for point in self._stroke_points])
            )
        painter.restore()
        if self.tool == "brush" and self._hover is not None:
            radius = self.brush_diameter * self.zoom / 2.0
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 170), 3))
            painter.drawEllipse(self._hover, radius, radius)
            painter.setPen(
                QPen(
                    self.ERASE_COLOR if self._hover_erase else self.LASSO_COLOR,
                    1,
                )
            )
            painter.drawEllipse(self._hover, radius, radius)


class TelescopeSpikesWindow(QMainWindow):
    """Main window: controls on the left, preview on the right."""

    HIGHLIGHT_OPACITY = 0.85
    SEND_LABEL = "Send to Siril"

    def __init__(self, siril: s.SirilInterface):
        super().__init__()
        self.siril = siril
        self.setWindowTitle(APP_TITLE)
        self.resize(1220, 820)

        with self.siril.image_lock():
            image = self.siril.get_image()
            if image is None or image.data is None:
                raise RuntimeError("No image is currently loaded in Siril.")
            raw = np.array(image.data, copy=True)

        raw_hwc, self.layout = canonical_hwc(raw)
        # Siril stores rows bottom-up (FITS convention). All processing runs in
        # top-down display order so the preview, mask and spike angles match
        # what Siril shows; on_push_done flips the result back.
        self.raw_hwc = np.flipud(raw_hwc)
        if self.raw_hwc.shape[2] not in (1, 3):
            raise RuntimeError(
                "RGBA and other multi-channel images are not supported. "
                "Load a mono or RGB stars-only image."
            )
        self.base_full, self.scale = normalize_image(self.raw_hwc)
        if self.scale.input_clipped:
            self.siril.log(
                f"{APP_TITLE}: the float image contains values outside 0..1. "
                "They are clipped for processing, but pixels the spikes do "
                "not touch are returned unchanged."
            )
        # Catalog brightness needs a plate solution: None while it can be
        # used, otherwise the reason it can't.
        self.plate_solved = image_plate_solved(self.siril, self.base_full.shape[:2])
        self.catalog_unavailable_reason: str | None = (
            None if self.plate_solved else self.UNSOLVED_REASON
        )
        # A plate solution copied from another file is kept only once the
        # catalog stars line up with it: (the image's previous header, the
        # file name) until then.
        self.pending_plate_solution: tuple[str, str] | None = None
        # Shown in the status bar once the next preview is done, which clears
        # earlier messages.
        self.status_after_preview: str | None = None
        # The star source the user chose, which is saved. Size in image is
        # shown in its place while Catalog brightness can't be used.
        self.preferred_star_source = DEFAULT_SETTINGS["star_source"]

        # The window opens with the saved settings; Save settings replaces
        # them and Reset to saved returns to them.
        self.settings_store = settings_store()
        self.saved_settings = load_settings(self.settings_store)
        # Display images for the original/processed toggle, so switching
        # views never recomputes the spikes. The processed image is the
        # latest finished preview; it is None until one arrives at the
        # current resolution.
        self._processed_image: QImage | None = None
        self.set_preview_base(self.saved_settings["preview_resolution"])
        # View state to restore when Space is released; None while Space is
        # not held.
        self._space_restore_view: bool | None = None

        # Mask strokes in full-resolution coordinates; masks at any resolution
        # are rasterized from these on demand. Each edit pushes the previous
        # stroke tuple onto the undo history.
        self.mask_strokes: tuple[MaskStroke, ...] = ()
        self._mask_history: list[tuple[MaskStroke, ...]] = []
        # Blocked-spikes mask at the preview resolution (1.0 = blocked), or
        # None when nothing is blocked.
        self.preview_mask: np.ndarray | None = None

        self.viewer = ZoomPreview()
        self._create_controls()
        self._create_layout()

        self.worker = SpikeWorker(self.base_full, self.siril, self)
        self.worker.status_changed.connect(self.on_worker_status)
        self.worker.selection_counted.connect(self.on_selection_counted)
        self.worker.catalog_unavailable.connect(self.on_catalog_unavailable)
        self.worker.catalog_loaded.connect(self.on_catalog_loaded)
        self.worker.preview_done.connect(self.on_preview_done)
        self.worker.preview_failed.connect(self.on_preview_failed)
        self.worker.push_done.connect(self.on_push_done)
        self.worker.push_failed.connect(self.on_push_failed)
        self.worker.start()
        self._preview_job_id = 0
        # Space shows the original while held, wherever keyboard focus is.
        QApplication.instance().installEventFilter(self)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(240)
        self.timer.timeout.connect(self.request_preview)

        self._connect_signals()
        self.apply_settings(self.saved_settings)
        self.set_reset_values(self.saved_settings)
        self.update_catalog_availability()
        self.update_star_source_controls()
        self.update_spike_controls()
        self.update_mask_enabled()
        self.update_brush_size()
        # The updates above schedule a preview; start it right away instead.
        self.timer.stop()
        self.request_preview()

    # ----- construction ------------------------------------------------------

    def _create_controls(self) -> None:
        # Viewer toolbar.
        self.fit_button = QPushButton("Fit to viewer")
        self.fit_button.setToolTip(
            "Fit the whole image in the viewer. Double-clicking the image does "
            "the same."
        )
        self.preview_resolution_combo = QComboBox()
        for label, max_side in PREVIEW_RESOLUTIONS:
            self.preview_resolution_combo.addItem(label, max_side)
        self.preview_resolution_combo.setCurrentIndex(
            self.preview_resolution_combo.findData(
                DEFAULT_SETTINGS["preview_resolution"]
            )
        )
        self.preview_resolution_combo.setToolTip(
            "Size of the preview image. Lower resolutions update faster. Stars "
            "are always selected and measured on the full-resolution image, so "
            "every preview resolution shows the same stars and spike brightness "
            "as the result sent to Siril."
        )
        self.show_original_button = QPushButton("Show original")
        self.show_original_button.setCheckable(True)
        self.show_original_button.setToolTip(
            "Show the original image instead of the preview with spikes. Hold "
            "Space to show it only while the key is down."
        )

        # Star selection.
        defaults = DEFAULT_SETTINGS
        self.star_source_combo = QComboBox()
        self.star_source_combo.addItem("Catalog brightness", "catalog")
        self.star_source_combo.addItem("Size in image", "image")
        self.star_source_note = QLabel()
        self.star_source_note.setWordWrap(True)
        self.star_source_note.setStyleSheet("QLabel { color: #d29922; }")
        self.copy_solution_button = QPushButton("Copy plate solution…")
        self.copy_solution_button.setToolTip(
            "Copy the plate solution from a FITS file of the same image, such "
            "as the original or its starless version, into the image in Siril. "
            "The file must have the same size and crop. The copy is kept only "
            "if the catalog stars line up with the image's stars."
        )
        self.magnitude_limit_control = NumericControl(
            *MAGNITUDE_LIMIT_RANGE, 0.1, defaults["magnitude_limit"], 1, " mag"
        )
        self.magnitude_fade_control = NumericControl(
            *MAGNITUDE_FADE_RANGE, 0.1, defaults["magnitude_fade"], 1, " mag"
        )
        self.length_follows_brightness_control = NumericControl(
            0, 100, 1, defaults["length_follows_brightness"], 0, "%"
        )
        self.min_diameter_control = NumericControl(
            1, 300, 1, defaults["min_diameter"], 0, " px"
        )
        self.feather_control = NumericControl(
            0.5, 40.0, 0.5, defaults["feather"], 1, " px"
        )
        self.selection_count_label = QLabel()
        self.selection_count_label.setToolTip(
            "Stars the current settings select, including stars fading in. "
            "Stars in masked areas are counted too."
        )
        self.highlight_checkbox = QCheckBox("Highlight selected stars")
        self.highlight_checkbox.setToolTip(
            "Tint the stars that get spikes green in the preview. A fainter "
            "tint means weaker spikes. The tint is never sent to Siril."
        )

        # Spikes.
        self.spike_pattern_combo = QComboBox()
        for key, label in SPIKE_PATTERNS:
            self.spike_pattern_combo.addItem(label, key)
        self.spike_pattern_combo.setCurrentIndex(
            self.spike_pattern_combo.findData(defaults["spike_pattern"])
        )
        self.angle_control = NumericControl(
            0.0, 180.0, 1.0, defaults["angle"], 1, "°"
        )
        self.length_control = NumericControl(
            2.0, 600.0, 2.0, defaults["length"], 0, " px"
        )
        self.alternate_length_control = NumericControl(
            10, 200, 1, defaults["alternate_length"], 0, "%"
        )
        self.width_control = NumericControl(
            0.0, 10.0, 0.10, defaults["width"], 2, " px"
        )
        self.strength_control = NumericControl(
            0.0, 2.0, 0.05, defaults["strength"], 2
        )
        self.fringes_control = NumericControl(
            0.0, 100.0, 1.0, defaults["fringes"], 0, "%"
        )
        self.fringe_spacing_control = NumericControl(
            2.0, 100.0, 0.5, defaults["fringe_spacing"], 1, " px"
        )

        # Mask.
        self.mask_enabled_checkbox = QCheckBox("Enable mask")
        self.mask_enabled_checkbox.setToolTip(
            "Use the painted mask to limit where spikes are added. While off, "
            "the painted areas are kept but ignored."
        )
        self.mask_mode_combo = QComboBox()
        self.mask_mode_combo.addItem("Exclude painted areas", "exclude")
        self.mask_mode_combo.addItem("Include only painted areas", "include")

        # Tool selection: exactly one of pan, lasso and brush is active.
        self.pan_button = QPushButton("Pan")
        self.lasso_button = QPushButton("Lasso")
        self.brush_button = QPushButton("Brush")
        self.mask_tool_group = QButtonGroup(self)
        for tool_name, button in (
            ("pan", self.pan_button),
            ("lasso", self.lasso_button),
            ("brush", self.brush_button),
        ):
            button.setCheckable(True)
            button.setProperty("tool_name", tool_name)
            self.mask_tool_group.addButton(button)
        self.pan_button.setChecked(True)
        self.pan_button.setToolTip(
            "Drag the image to move around. With any tool, middle-drag or "
            "Cmd/Ctrl-drag also pans."
        )
        self.lasso_button.setToolTip(
            "Drag on the image to outline an area. Releasing closes the outline."
        )
        self.brush_button.setToolTip(
            "Paint on the image with a round brush. [ and ] change the brush "
            "size."
        )

        # Paint mode for the lasso and brush.
        self.add_button = QPushButton("Add")
        self.erase_button = QPushButton("Erase")
        self.mask_paint_group = QButtonGroup(self)
        for button in (self.add_button, self.erase_button):
            button.setCheckable(True)
            self.mask_paint_group.addButton(button)
        self.add_button.setChecked(True)
        self.add_button.setToolTip(
            "Lasso and brush strokes add to the painted area. Hold Option/Alt "
            "while starting a stroke to erase instead."
        )
        self.erase_button.setToolTip(
            "Lasso and brush strokes remove from the painted area. Hold "
            "Option/Alt while starting a stroke to add instead."
        )

        self.brush_size_control = NumericControl(
            2, 1000, 1, defaults["brush_size"], 0, " px"
        )
        self.undo_mask_button = QPushButton("Undo")
        self.undo_mask_button.setToolTip("Undo the last mask edit (Cmd/Ctrl+Z).")
        self.clear_mask_button = QPushButton("Clear")
        self.clear_mask_button.setToolTip(
            "Remove all painted areas. Undo brings them back."
        )
        self.show_mask_checkbox = QCheckBox("Show mask overlay")
        self.show_mask_checkbox.setToolTip(
            "Tint the areas where spikes are blocked blue in the preview."
        )

        # Actions.
        self.reset_button = QPushButton("Reset to defaults")
        self.reset_button.setToolTip(
            "Restore every control to its default value and turn the mask "
            "off. Painted mask areas are kept."
        )
        self.reset_saved_button = QPushButton("Reset to saved")
        self.reset_saved_button.setToolTip(
            "Restore the settings last saved with Save settings and turn the "
            "mask off. Painted mask areas are kept."
        )
        self.save_settings_button = QPushButton("Save settings")
        self.save_settings_button.setToolTip(
            f"Save the current settings. {APP_TITLE} opens with them next "
            "time. The painted mask and Enable mask are not saved."
        )
        self.push_button = QPushButton(self.SEND_LABEL)
        self.push_button.setMinimumHeight(42)
        self.push_button.setStyleSheet(
            "QPushButton { background-color: #238636; color: white; "
            "font-weight: bold; padding: 8px 16px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #5c6f61; }"
        )
        self.close_button = QPushButton("Close")
        self.close_button.setMinimumHeight(42)

    def add_form_row(
        self, form: QFormLayout, label_text: str, field, tooltip: str
    ) -> QLabel:
        """Add a labeled row, showing ``tooltip`` on the label and the field."""
        label = QLabel(label_text)
        label.setToolTip(tooltip)
        if isinstance(field, QWidget):
            field.setToolTip(tooltip)
        form.addRow(label, field)
        self._form_labels.append(label)
        return label

    @staticmethod
    def button_row(*buttons: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        for button in buttons:
            row.addWidget(button)
        return row

    def _create_layout(self) -> None:
        # Row labels of every section, sized alike so the controls line up.
        self._form_labels: list[QLabel] = []
        identity = QLabel(
            f"<div style='font-size: 22px; font-weight: bold;'>{APP_TITLE}</div>"
            f"<div>Version {APP_VERSION} · {APP_AUTHOR}</div>"
            "<div style='color: #8b949e;'>Based on Aster by "
            "Panagiotis Stefos</div>"
        )
        identity.setTextFormat(Qt.TextFormat.RichText)
        identity.setWordWrap(True)
        identity.setStyleSheet("QLabel { padding: 6px 4px 4px 4px; }")
        self.input_note = QLabel()
        self.input_note.setWordWrap(True)
        self.input_note.setStyleSheet(
            "QLabel { color: #d29922; font-weight: bold; padding: 0 4px 6px 4px; }"
        )

        selection_form = QFormLayout()
        self.selection_form = selection_form
        self.add_form_row(
            selection_form,
            "Select stars by",
            self.star_source_combo,
            "How stars are chosen for spikes.\n"
            "Catalog brightness: stars from Siril's local Gaia catalog, chosen "
            "and sized by magnitude. Works on full images with nebulae and "
            "galaxies. Needs a plate-solved image.\n"
            "Size in image: stars detected in the image, chosen and sized by "
            "diameter. Needs a stars-only image.",
        )
        selection_form.addRow(self.star_source_note)
        selection_form.addRow(self.copy_solution_button)
        self.add_form_row(
            selection_form,
            "Magnitude limit",
            self.magnitude_limit_control,
            "Stars at least this bright (this magnitude or lower) get full "
            "spikes. Higher values select more, fainter stars.",
        )
        self.add_form_row(
            selection_form,
            "Fade range",
            self.magnitude_fade_control,
            "Stars up to this many magnitudes fainter than the limit get "
            "spikes that fade in with brightness.",
        )
        self.add_form_row(
            selection_form,
            "Length follows brightness",
            self.length_follows_brightness_control,
            "How much shorter the spikes of fainter stars are than those of "
            "the brightest selected star.\n"
            "0%: every selected star gets spikes of the full Length.\n"
            "100%: length follows the square root of the star's brightness, as "
            "diffraction spikes do in telescope images. A star 5 magnitudes "
            "fainter gets spikes a tenth as long.",
        )
        self.add_form_row(
            selection_form,
            "Minimum diameter",
            self.min_diameter_control,
            "Stars at least this wide get full spikes. Diameter is measured in "
            "full-resolution pixels out to the faint edge of the star's halo.",
        )
        self.add_form_row(
            selection_form,
            "Cutoff feather",
            self.feather_control,
            "Stars up to this many pixels below the minimum diameter get "
            "spikes that fade in with size.",
        )
        selection_form.addRow(self.selection_count_label)
        selection_form.addRow(self.highlight_checkbox)
        self.selection_section = CollapsibleSection(
            "Star selection", "Show or hide the star selection controls."
        )
        self.selection_section.set_content_layout(selection_form)

        spikes_form = QFormLayout()
        self.add_form_row(
            spikes_form,
            "Pattern",
            self.spike_pattern_combo,
            "Spike pattern around each star:\n"
            "4 spikes: a cross, like Hubble or a Newtonian reflector.\n"
            "6 and 8 spikes: evenly spaced, every second spike at Secondary "
            "length.\n"
            "JWST: six main spikes and a short pair at Secondary length.\n"
            "Roman: twelve spikes in pairs 25° apart.",
        )
        self.add_form_row(
            spikes_form,
            "Angle",
            self.angle_control,
            "Rotation of the spike pattern, counter-clockwise from horizontal.",
        )
        self.add_form_row(
            spikes_form,
            "Length",
            self.length_control,
            "Spike length, in full-resolution pixels, on the brightest selected "
            "star (Catalog brightness) or the largest (Size in image). Fainter "
            "or smaller stars get shorter spikes.",
        )
        self.alternate_length_label = self.add_form_row(
            spikes_form,
            "Secondary length",
            self.alternate_length_control,
            "Length of the secondary spikes as a percentage of Length: every "
            "second spike in the 6- and 8-spike patterns, and the short pair "
            "in the JWST pattern.",
        )
        self.add_form_row(
            spikes_form,
            "Width",
            self.width_control,
            "Width of the spike lines in full-resolution pixels. 0 draws crisp "
            "one-pixel lines; larger values draw softer, wider lines.",
        )
        self.add_form_row(
            spikes_form,
            "Strength",
            self.strength_control,
            "Spike brightness. Each star's spikes are also scaled by the "
            "star's own brightness.",
        )
        self.add_form_row(
            spikes_form,
            "Fringes",
            self.fringes_control,
            "Diffraction fringes, as in space-telescope images: beads along "
            "each spike that separate into color bands away from the star, "
            "with red reaching farther than blue. 0 draws smooth spikes. The "
            "total spike light and color stay the same.",
        )
        self.fringe_spacing_label = self.add_form_row(
            spikes_form,
            "Fringe spacing",
            self.fringe_spacing_control,
            "Distance between beads in green light, in full-resolution "
            "pixels. Available when Fringes is above 0.",
        )
        self.spikes_section = CollapsibleSection(
            "Spikes", "Show or hide the spike shape controls."
        )
        self.spikes_section.set_content_layout(spikes_form)

        mask_form = QFormLayout()
        self.add_form_row(
            mask_form,
            "Mode",
            self.mask_mode_combo,
            "Exclude: no spikes inside painted areas.\n"
            "Include: spikes only inside painted areas; with nothing painted, "
            "no spikes are added.",
        )
        self.add_form_row(
            mask_form,
            "Tool",
            self.button_row(self.pan_button, self.lasso_button, self.brush_button),
            "Choose how dragging on the image works: pan, outline an area, or "
            "paint with a brush.",
        )
        self.add_form_row(
            mask_form,
            "Paint",
            self.button_row(self.add_button, self.erase_button),
            "Whether lasso and brush strokes add to or erase from the painted "
            "area. Hold Option/Alt while starting a stroke to use the other.",
        )
        self.add_form_row(
            mask_form,
            "Brush size",
            self.brush_size_control,
            "Brush diameter in full-resolution pixels. [ and ] change it.",
        )
        mask_form.addRow(
            self.button_row(self.undo_mask_button, self.clear_mask_button)
        )
        mask_form.addRow(self.show_mask_checkbox)
        mask_help = QLabel(
            "Choose Lasso or Brush, then draw on the image. Hold Option/Alt to "
            "erase with either tool, or Cmd/Ctrl to pan."
        )
        mask_help.setWordWrap(True)
        mask_form.addRow(mask_help)
        self.mask_section = CollapsibleSection(
            "Mask", "Show or hide the mask controls.", expanded=False
        )
        self.mask_section.add_header_widget(self.mask_enabled_checkbox)
        self.mask_section.set_content_layout(mask_form)

        left = QVBoxLayout()
        left.addWidget(identity)
        left.addWidget(self.input_note)
        left.addWidget(self.selection_section)
        left.addWidget(self.spikes_section)
        left.addWidget(self.mask_section)
        left.addSpacing(6)
        left.addLayout(
            self.button_row(
                self.reset_button, self.reset_saved_button, self.save_settings_button
            )
        )
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        # Size hints are only accurate once the style has polished the
        # widgets (fonts, margins), so polish the panel before measuring it.
        left_widget.ensurePolished()
        label_width = max(label.sizeHint().width() for label in self._form_labels)
        for label in self._form_labels:
            label.setMinimumWidth(label_width)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_widget)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        # Wide enough for every section expanded, plus a vertical scroll bar,
        # so nothing is ever clipped. Collapsed sections do not count toward
        # size hints, so measure with the Mask section briefly expanded.
        self.mask_section.set_expanded(True)
        panel_width = max(
            380,
            left_widget.minimumSizeHint().width()
            + left_scroll.verticalScrollBar().sizeHint().width(),
        )
        self.mask_section.set_expanded(False)
        left_scroll.setMinimumWidth(panel_width)
        left_scroll.setMaximumWidth(max(panel_width, 440))

        toolbar = QHBoxLayout()
        toolbar.addWidget(self.fit_button)
        toolbar.addWidget(self.preview_resolution_combo)
        toolbar.addWidget(self.show_original_button)
        toolbar.addStretch(1)

        actions = QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(self.close_button)
        actions.addWidget(self.push_button)

        viewer_column = QVBoxLayout()
        viewer_column.addLayout(toolbar)
        viewer_column.addWidget(self.viewer, 1)
        viewer_column.addLayout(actions)

        root = QHBoxLayout()
        root.addWidget(left_scroll, 0)
        root.addLayout(viewer_column, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        # Create the status bar up front so status messages do not shift the
        # layout when they first appear.
        self.shortcut_hint = SecondaryLabel(
            "Space: show original  ·  Double-click: fit  ·  Wheel: zoom  ·  "
            "Cmd/Ctrl-drag: pan"
        )
        self.shortcut_hint.setContentsMargins(0, 0, 6, 0)
        self.statusBar().addPermanentWidget(self.shortcut_hint)

    def _connect_signals(self) -> None:
        for control in self.spike_setting_controls():
            if isinstance(control, QComboBox):
                control.currentIndexChanged.connect(self.schedule_preview)
            elif isinstance(control, QCheckBox):
                control.stateChanged.connect(self.schedule_preview)
            else:
                control.valueChanged.connect(self.schedule_preview)
        self.spike_pattern_combo.currentIndexChanged.connect(
            self.update_spike_controls
        )
        self.fringes_control.valueChanged.connect(self.update_spike_controls)
        self.star_source_combo.currentIndexChanged.connect(
            self.update_star_source_controls
        )
        # Only a choice the user makes changes the saved star source.
        self.star_source_combo.activated.connect(self.on_star_source_chosen)
        self.copy_solution_button.clicked.connect(self.on_copy_plate_solution)

        self.viewer.stroke_committed_callback = self.on_mask_stroke
        self.viewer.stroke_withdrawn_callback = self.undo_mask_edit
        self.mask_enabled_checkbox.toggled.connect(self.update_mask_enabled)
        self.mask_tool_group.buttonToggled.connect(self.on_mask_tool_toggled)
        self.erase_button.toggled.connect(self.viewer.set_erase_mode)
        self.brush_size_control.valueChanged.connect(self.update_brush_size)
        self.mask_mode_combo.currentIndexChanged.connect(self.on_mask_mode_changed)
        self.undo_mask_button.clicked.connect(self.undo_mask_edit)
        self.clear_mask_button.clicked.connect(self.clear_mask)
        self.show_mask_checkbox.toggled.connect(self.viewer.set_mask_visible)
        QShortcut(QKeySequence.StandardKey.Undo, self).activated.connect(
            self.on_undo_shortcut
        )
        QShortcut(QKeySequence("["), self).activated.connect(
            lambda: self.step_brush_size(1.0 / BRUSH_SIZE_STEP)
        )
        QShortcut(QKeySequence("]"), self).activated.connect(
            lambda: self.step_brush_size(BRUSH_SIZE_STEP)
        )

        self.preview_resolution_combo.currentIndexChanged.connect(
            self.update_preview_resolution
        )
        self.show_original_button.toggled.connect(self.update_show_original)
        self.fit_button.clicked.connect(self.viewer.fit_to_viewer)
        self.reset_button.clicked.connect(
            lambda: self.reset_controls(DEFAULT_SETTINGS)
        )
        self.reset_saved_button.clicked.connect(
            lambda: self.reset_controls(self.saved_settings)
        )
        self.save_settings_button.clicked.connect(self.save_current_settings)
        self.push_button.clicked.connect(self.push_to_siril)
        self.close_button.clicked.connect(self.close)

    def spike_setting_controls(self) -> tuple:
        """Controls whose changes alter the spikes or their highlight."""
        return (
            self.star_source_combo,
            self.magnitude_limit_control,
            self.magnitude_fade_control,
            self.length_follows_brightness_control,
            self.min_diameter_control,
            self.feather_control,
            self.highlight_checkbox,
            self.spike_pattern_combo,
            self.angle_control,
            self.length_control,
            self.alternate_length_control,
            self.width_control,
            self.strength_control,
            self.fringes_control,
            self.fringe_spacing_control,
        )

    # ----- window events -------------------------------------------------------

    def closeEvent(self, event) -> None:
        QApplication.instance().removeEventFilter(self)
        self.worker.stop()
        if self.pending_plate_solution is not None:
            self.restore_previous_header(
                "The window closed before the catalog stars were checked."
            )
        super().closeEvent(event)

    def eventFilter(self, watched, event) -> bool:
        """
        Hold Space to show the original image. The key is consumed while this
        window is active so it never also presses a focused button, toggles a
        checkbox or edits a value box.

        Holding the pan key (Command on macOS, Ctrl elsewhere) is passed to
        the viewer, wherever keyboard focus is, so its cursor shows the pan
        hand. The key still reaches its target, so shortcuts such as Cmd+Z
        keep working.

        Tooltips of this window's widgets are shown wrapped (see
        wrap_tooltip).
        """
        etype = event.type()
        if (
            etype == QEvent.Type.ToolTip
            and isinstance(watched, QWidget)
            and watched.toolTip()
            and watched.window() is self
        ):
            QToolTip.showText(
                event.globalPos(),
                wrap_tooltip(watched.toolTip()),
                watched,
                QRect(),
                watched.toolTipDuration(),
            )
            return True
        if (
            etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() == Qt.Key.Key_Space
            and self.isActiveWindow()
            and QApplication.activePopupWidget() is None
        ):
            if not event.isAutoRepeat():
                if etype == QEvent.Type.KeyPress:
                    self.begin_original_peek()
                else:
                    self.end_original_peek()
            return True
        if (
            etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() == Qt.Key.Key_Control
            and self.isActiveWindow()
        ):
            self.viewer.set_pan_key_held(etype == QEvent.Type.KeyPress)
        if etype == QEvent.Type.WindowDeactivate and watched is self:
            # Key releases go elsewhere once the window loses focus.
            self.end_original_peek()
            self.viewer.set_pan_key_held(False)
        return super().eventFilter(watched, event)

    def begin_original_peek(self) -> None:
        if self._space_restore_view is not None:
            return
        self._space_restore_view = self.show_original_button.isChecked()
        self.show_original_button.setChecked(True)

    def end_original_peek(self) -> None:
        if self._space_restore_view is None:
            return
        restore_view = self._space_restore_view
        self._space_restore_view = None
        self.show_original_button.setChecked(restore_view)

    # ----- spike controls ------------------------------------------------------

    def spike_pattern(self) -> str:
        return str(self.spike_pattern_combo.currentData())

    def update_spike_controls(self, *_args) -> None:
        secondary_enabled = self.spike_pattern() in SECONDARY_LENGTH_PATTERNS
        self.alternate_length_control.setEnabled(secondary_enabled)
        self.alternate_length_label.setEnabled(secondary_enabled)
        fringes_enabled = self.fringes_control.value() > 0.0
        self.fringe_spacing_control.setEnabled(fringes_enabled)
        self.fringe_spacing_label.setEnabled(fringes_enabled)

    # ----- star source -----------------------------------------------------------

    UNSOLVED_REASON = (
        "The image isn't plate-solved. Plate-solve it in Siril, or copy the "
        "plate solution from another file of the same image."
    )

    INPUT_NOTES = {
        "catalog": "Use a stretched (non-linear), plate-solved image.",
        "image": "Use a stretched (non-linear) stars-only image.",
    }

    def star_source(self) -> str:
        """The star source in use: "catalog" or "image"."""
        return str(self.star_source_combo.currentData())

    def update_star_source_controls(self, *_args) -> None:
        """Show the selection controls of the star source in use."""
        catalog = self.star_source() == "catalog"
        for control in (
            self.magnitude_limit_control,
            self.magnitude_fade_control,
            self.length_follows_brightness_control,
        ):
            self.selection_form.setRowVisible(control, catalog)
        for control in (self.min_diameter_control, self.feather_control):
            self.selection_form.setRowVisible(control, not catalog)
        self.input_note.setText(self.INPUT_NOTES[self.star_source()])

    def show_star_source(self, star_source: str) -> None:
        """Show ``star_source``, or Size in image while the catalog can't be used."""
        if self.catalog_unavailable_reason is not None:
            star_source = "image"
        self.star_source_combo.setCurrentIndex(
            self.star_source_combo.findData(star_source)
        )

    def update_catalog_availability(self) -> None:
        """Offer Catalog brightness only while it can be used, saying why not."""
        reason = self.catalog_unavailable_reason
        combo = self.star_source_combo
        catalog_index = combo.findData("catalog")
        combo.model().item(catalog_index).setEnabled(reason is None)
        combo.setItemData(
            catalog_index,
            reason
            or "Stars from Siril's local Gaia catalog, chosen and sized by "
            "magnitude. Needs a plate-solved image.",
            Qt.ItemDataRole.ToolTipRole,
        )
        combo.setItemData(
            combo.findData("image"),
            "Stars detected in the image, chosen and sized by diameter. Needs a "
            "stars-only image.",
            Qt.ItemDataRole.ToolTipRole,
        )
        note = f"Catalog brightness is unavailable. {reason}" if reason else ""
        self.star_source_note.setText(note)
        self.star_source_note.setToolTip(note)
        self.star_source_note.setVisible(reason is not None)
        self.selection_form.setRowVisible(
            self.copy_solution_button, not self.plate_solved
        )
        self.show_star_source(self.preferred_star_source)

    def on_star_source_chosen(self, _index: int) -> None:
        self.preferred_star_source = self.star_source()

    def on_catalog_unavailable(self, reason: str) -> None:
        if self.pending_plate_solution is not None:
            self.remove_copied_plate_solution(reason)
            return
        self.catalog_unavailable_reason = reason
        self.siril.log(f"{APP_TITLE}: Catalog brightness is unavailable. {reason}")
        self.update_catalog_availability()

    def on_copy_plate_solution(self) -> None:
        folder = ""
        with contextlib.suppress(Exception):
            folder = self.siril.get_siril_wd() or ""
        path, _file_filter = QFileDialog.getOpenFileName(
            self, "Copy plate solution from", folder, FITS_FILE_FILTER
        )
        if path:
            self.copy_plate_solution_from(path)

    def copy_plate_solution_from(self, path: str) -> None:
        """
        Copy the plate solution in the FITS file ``path`` into the image in
        Siril and switch to Catalog brightness, whose star loading checks it.
        """
        try:
            previous = copy_plate_solution(self.siril, path, self.base_full.shape[:2])
        except PlateSolutionError as exc:
            QMessageBox.warning(
                self, APP_TITLE, f"Could not copy the plate solution:\n\n{exc}"
            )
            return
        name = os.path.basename(path)
        self.pending_plate_solution = (previous, name)
        self.plate_solved = True
        self.worker.forget_catalog()
        self.catalog_unavailable_reason = None
        self.preferred_star_source = "catalog"
        self.update_catalog_availability()
        self.statusBar().showMessage(f"Checking the plate solution from {name}…")
        self.schedule_preview()

    def on_catalog_loaded(self, flipped: bool) -> None:
        """Keep a copied plate solution once the catalog stars line up with it."""
        if self.pending_plate_solution is None:
            return
        if flipped:
            self.remove_copied_plate_solution(
                "The catalog stars line up only with the image flipped vertically."
            )
            return
        _previous, name = self.pending_plate_solution
        self.pending_plate_solution = None
        self.siril.log(f"{APP_TITLE}: copied the plate solution from {name}.")
        self.status_after_preview = f"Plate solution copied from {name}."

    def restore_previous_header(self, reason: str) -> tuple[str, bool]:
        """
        Give the image in Siril its header from before the plate solution was
        copied, and log it with ``reason``. The message and whether Siril
        took the header.
        """
        previous, name = self.pending_plate_solution
        self.pending_plate_solution = None
        restored = restore_image_header(self.siril, previous)
        outcome = "was removed" if restored else "couldn't be removed"
        message = f"The plate solution copied from {name} {outcome}. {reason}"
        self.siril.log(f"{APP_TITLE}: {message}")
        return message, restored

    def remove_copied_plate_solution(self, reason: str) -> None:
        """Remove a copied plate solution the catalog stars don't line up with."""
        message, restored = self.restore_previous_header(reason)
        self.worker.forget_catalog()
        self.plate_solved = not restored
        self.catalog_unavailable_reason = message
        self.update_catalog_availability()

    def on_selection_counted(self, job_id: int, count: int) -> None:
        if job_id != self._preview_job_id:
            return
        self.selection_count_label.setText(
            f"{count} star{'' if count == 1 else 's'} selected"
        )

    def spike_parameters(self, preview: bool = False) -> dict:
        # All sizes are in full-resolution pixels; render_scale converts
        # spike length and width to the preview resolution.
        star_source = self.star_source()
        if star_source == "catalog":
            selection = {
                "magnitude_limit": self.magnitude_limit_control.value(),
                "magnitude_fade": self.magnitude_fade_control.value(),
            }
            sizing = {
                "length_exponent": catalog_length_exponent(
                    self.length_follows_brightness_control.value()
                )
            }
        else:
            selection = {
                "min_diameter": max(1.0, self.min_diameter_control.value()),
                "feather": max(0.1, self.feather_control.value()),
            }
            sizing = {}
        return {
            "star_source": star_source,
            "selection": selection,
            "sizing": sizing,
            "strength": self.strength_control.value(),
            "length": max(2.0, self.length_control.value()),
            "width": max(0.0, self.width_control.value()),
            "angle": self.angle_control.value(),
            "pattern": self.spike_pattern(),
            "secondary_length_ratio": self.alternate_length_control.value() / 100.0,
            "fringes": self.fringes_control.value() / 100.0,
            "fringe_spacing": max(1.0, self.fringe_spacing_control.value()),
            "render_scale": self.preview_scale if preview else 1.0,
        }

    # ----- settings --------------------------------------------------------------

    def current_settings(self) -> dict:
        """The control values that are saved between sessions."""
        return {
            "star_source": self.preferred_star_source,
            "magnitude_limit": self.magnitude_limit_control.value(),
            "magnitude_fade": self.magnitude_fade_control.value(),
            "length_follows_brightness": self.length_follows_brightness_control.value(),
            "min_diameter": self.min_diameter_control.value(),
            "feather": self.feather_control.value(),
            "highlight": self.highlight_checkbox.isChecked(),
            "spike_pattern": self.spike_pattern(),
            "angle": self.angle_control.value(),
            "length": self.length_control.value(),
            "alternate_length": self.alternate_length_control.value(),
            "width": self.width_control.value(),
            "strength": self.strength_control.value(),
            "fringes": self.fringes_control.value(),
            "fringe_spacing": self.fringe_spacing_control.value(),
            "preview_resolution": int(self.preview_resolution_combo.currentData()),
            "mask_mode": str(self.mask_mode_combo.currentData()),
            "brush_size": self.brush_size_control.value(),
            "show_mask_overlay": self.show_mask_checkbox.isChecked(),
        }

    def apply_settings(self, settings: dict) -> None:
        """Set the saved controls; numeric values are clamped to their ranges."""
        self.preferred_star_source = settings["star_source"]
        self.show_star_source(settings["star_source"])
        self.magnitude_limit_control.setValue(settings["magnitude_limit"])
        self.magnitude_fade_control.setValue(settings["magnitude_fade"])
        self.length_follows_brightness_control.setValue(
            settings["length_follows_brightness"]
        )
        self.min_diameter_control.setValue(settings["min_diameter"])
        self.feather_control.setValue(settings["feather"])
        self.highlight_checkbox.setChecked(settings["highlight"])
        self.spike_pattern_combo.setCurrentIndex(
            self.spike_pattern_combo.findData(settings["spike_pattern"])
        )
        self.angle_control.setValue(settings["angle"])
        self.length_control.setValue(settings["length"])
        self.alternate_length_control.setValue(settings["alternate_length"])
        self.width_control.setValue(settings["width"])
        self.strength_control.setValue(settings["strength"])
        self.fringes_control.setValue(settings["fringes"])
        self.fringe_spacing_control.setValue(settings["fringe_spacing"])
        self.preview_resolution_combo.setCurrentIndex(
            self.preview_resolution_combo.findData(settings["preview_resolution"])
        )
        self.mask_mode_combo.setCurrentIndex(
            self.mask_mode_combo.findData(settings["mask_mode"])
        )
        self.brush_size_control.setValue(settings["brush_size"])
        self.show_mask_checkbox.setChecked(settings["show_mask_overlay"])

    def numeric_setting_controls(self) -> dict[str, NumericControl]:
        """The slider controls of the saved settings, by setting name."""
        return {
            "magnitude_limit": self.magnitude_limit_control,
            "magnitude_fade": self.magnitude_fade_control,
            "length_follows_brightness": self.length_follows_brightness_control,
            "min_diameter": self.min_diameter_control,
            "feather": self.feather_control,
            "angle": self.angle_control,
            "length": self.length_control,
            "alternate_length": self.alternate_length_control,
            "width": self.width_control,
            "strength": self.strength_control,
            "fringes": self.fringes_control,
            "fringe_spacing": self.fringe_spacing_control,
            "brush_size": self.brush_size_control,
        }

    def set_reset_values(self, settings: dict) -> None:
        """Make double-clicking each slider restore its value in ``settings``."""
        for key, control in self.numeric_setting_controls().items():
            control.setResetValue(settings[key])

    def save_current_settings(self) -> None:
        settings = self.current_settings()
        if save_settings(self.settings_store, settings):
            self.saved_settings = settings
            self.set_reset_values(settings)
            self.statusBar().showMessage("Settings saved.", 4000)
        else:
            message = (
                f"Could not save the settings to {self.settings_store.fileName()}."
            )
            self.siril.log(f"{APP_TITLE}: {message}")
            self.statusBar().showMessage(message, 8000)

    def reset_controls(self, settings: dict) -> None:
        """
        Apply ``settings`` and return to the opening state: mask off and
        collapsed, Pan tool, Add, and the processed view. Painted mask areas
        and their undo history are kept.
        """
        self.apply_settings(settings)
        self.mask_enabled_checkbox.setChecked(False)
        self.mask_section.set_expanded(False)
        self.pan_button.setChecked(True)
        self.add_button.setChecked(True)
        self.show_original_button.setChecked(False)
        self.schedule_preview()

    # ----- mask editing ----------------------------------------------------------

    def mask_enabled(self) -> bool:
        return self.mask_enabled_checkbox.isChecked()

    def mask_include_mode(self) -> bool:
        return self.mask_mode_combo.currentData() == "include"

    def blocked_mask(
        self, shape: tuple[int, int], scale: float
    ) -> np.ndarray | None:
        """
        Mask of areas where spikes are blocked (1.0 = blocked) at the given
        resolution, or None when nothing is blocked or the mask is off.
        """
        if not self.mask_enabled():
            return None
        painted = rasterize_mask(self.mask_strokes, shape, scale)
        if self.mask_include_mode():
            if painted is None:
                return np.ones(shape, dtype=np.float32)
            return 1.0 - painted
        return painted

    def update_mask_enabled(self, *_args) -> None:
        """
        Apply the Enable mask setting. Enabling opens the Mask section;
        disabling returns to the Pan tool and grays out the mask controls,
        keeping the painted areas for later.
        """
        enabled = self.mask_enabled()
        if enabled:
            self.mask_section.set_expanded(True)
        else:
            self.pan_button.setChecked(True)
        self.mask_section.content.setEnabled(enabled)
        self.mask_changed()

    def on_mask_stroke(
        self, kind: str, points: list[tuple[float, float]], erase: bool
    ) -> None:
        # Strokes arrive in the pixels of the image on screen, which lags the
        # Preview resolution setting until the new preview is ready; store
        # them in full-resolution coordinates.
        inverse = 1.0 / self.displayed_scale()
        stroke = MaskStroke(
            kind=kind,
            points=tuple((x * inverse, y * inverse) for x, y in points),
            erase=erase,
            diameter=self.brush_size_control.value() if kind == "brush" else 0.0,
        )
        self.apply_mask_edit(self.mask_strokes + (stroke,))

    def apply_mask_edit(self, strokes: tuple[MaskStroke, ...]) -> None:
        self._mask_history.append(self.mask_strokes)
        self.mask_strokes = strokes
        self.mask_changed()

    def undo_mask_edit(self) -> None:
        if not self._mask_history:
            return
        self.mask_strokes = self._mask_history.pop()
        self.mask_changed()

    def on_undo_shortcut(self) -> None:
        if self.mask_enabled():
            self.undo_mask_edit()

    def clear_mask(self) -> None:
        if self.mask_strokes:
            self.apply_mask_edit(())

    def mask_changed(self) -> None:
        self.refresh_mask_overlay()
        self.update_mask_buttons()
        self.schedule_preview()

    def refresh_mask_overlay(self) -> None:
        self.preview_mask = self.blocked_mask(
            self.preview_base.shape[:2], self.preview_scale
        )
        self.viewer.set_blocked_mask(self.preview_mask)

    def update_mask_buttons(self) -> None:
        self.undo_mask_button.setEnabled(bool(self._mask_history))
        self.clear_mask_button.setEnabled(bool(self.mask_strokes))

    def on_mask_mode_changed(self, *_args) -> None:
        self.viewer.set_include_mode(self.mask_include_mode())
        self.refresh_mask_overlay()
        self.schedule_preview()

    def on_mask_tool_toggled(self, button: QPushButton, checked: bool) -> None:
        if not checked:
            return
        self.viewer.set_tool(button.property("tool_name"))

    def displayed_scale(self) -> float:
        """Pixels of the image on screen per full-resolution pixel."""
        shown = self.viewer.source_image
        if shown.isNull():
            return self.preview_scale
        return shown.width() / self.base_full.shape[1]

    def update_brush_size(self, *_args) -> None:
        self.viewer.set_brush_diameter(
            self.brush_size_control.value() * self.displayed_scale()
        )

    def step_brush_size(self, factor: float) -> None:
        if not self.mask_enabled():
            return
        self.brush_size_control.setValue(
            float(
                np.clip(
                    round(self.brush_size_control.value() * factor),
                    self.brush_size_control.spin.minimum(),
                    self.brush_size_control.spin.maximum(),
                )
            )
        )

    # ----- preview ---------------------------------------------------------------

    def schedule_preview(self, *_args) -> None:
        self.timer.start()

    def on_worker_status(self, message: str) -> None:
        if message:
            self.statusBar().showMessage(message)
        else:
            self.statusBar().clearMessage()

    def set_preview_base(self, requested: int) -> None:
        """
        Build the preview image for a Preview resolution choice: the longest
        side in pixels, or 0 for full resolution.
        """
        max_side = max(self.base_full.shape[:2]) if requested == 0 else requested
        self.preview_base = resize_preview(self.base_full, max_side)
        self.preview_scale = self.preview_base.shape[1] / self.base_full.shape[1]
        self._original_image = to_qimage(self.preview_base)
        self._processed_image = None
        self._preview_resolution = requested

    def update_preview_resolution(self, *_args) -> None:
        requested = int(self.preview_resolution_combo.currentData())
        if requested == self._preview_resolution:
            return
        self.set_preview_base(requested)
        # The viewer keeps the current image, and the view, until the new
        # preview is ready; the original appears at once if it is showing.
        if self.show_original_button.isChecked():
            self.show_current_view()
        self.refresh_mask_overlay()
        self.schedule_preview()

    def update_show_original(self, checked: bool) -> None:
        self.show_original_button.setText(
            "Showing original" if checked else "Show original"
        )
        self.show_current_view()

    def show_current_view(self) -> None:
        """
        Show the original or the latest processed preview. Until a processed
        preview exists at the current resolution, the original stands in.
        """
        if self.show_original_button.isChecked() or self._processed_image is None:
            self.viewer.set_source_image(self._original_image)
        else:
            self.viewer.set_source_image(self._processed_image)

    def request_preview(self) -> None:
        self._preview_job_id += 1
        self.worker.submit_preview(
            self._preview_job_id,
            dict(
                base_rgb=self.preview_base,
                blocked_mask=self.preview_mask,
                **self.spike_parameters(preview=True),
            ),
        )

    def on_preview_done(
        self, job_id: int, result: np.ndarray, selection: np.ndarray
    ) -> None:
        if job_id != self._preview_job_id:
            return
        self.statusBar().clearMessage()
        if self.status_after_preview is not None:
            self.statusBar().showMessage(self.status_after_preview, 8000)
            self.status_after_preview = None

        shown = result
        if self.highlight_checkbox.isChecked():
            shown = (
                np.repeat(shown, 3, axis=2) if shown.shape[2] == 1 else shown.copy()
            )
            alpha = np.clip(
                selection * self.HIGHLIGHT_OPACITY, 0.0, self.HIGHLIGHT_OPACITY
            )
            shown[..., 0] *= 1.0 - alpha
            shown[..., 1] = shown[..., 1] * (1.0 - alpha) + alpha
            shown[..., 2] *= 1.0 - alpha

        self._processed_image = to_qimage(shown)
        if not self.show_original_button.isChecked():
            self.viewer.set_source_image(self._processed_image)

    def on_preview_failed(self, job_id: int, message: str) -> None:
        if job_id != self._preview_job_id:
            return
        self.statusBar().showMessage(f"Preview error: {message}")

    # ----- push --------------------------------------------------------------------

    def push_to_siril(self) -> None:
        self.push_button.setEnabled(False)
        self.push_button.setText("Rendering full resolution…")
        self.worker.submit_push(
            dict(
                base_rgb=self.base_full,
                blocked_mask=self.blocked_mask(self.base_full.shape[:2], 1.0),
                **self.spike_parameters(preview=False),
            )
        )

    def on_push_done(self, result: np.ndarray) -> None:
        try:
            output_hwc = apply_effect_delta(
                self.raw_hwc, self.base_full, result, self.scale
            )
            # Return to Siril's bottom-up row order.
            output = restore_layout(np.flipud(output_hwc), self.layout)

            with self.siril.image_lock():
                current = self.siril.get_image()
                if current is None or current.data is None:
                    raise RuntimeError("The Siril image is no longer available.")
                if np.asarray(current.data).shape != output.shape:
                    raise RuntimeError(
                        f"The image loaded in Siril changed size while "
                        f"{APP_TITLE} was open."
                    )
                self.siril.undo_save_state("Star spikes")
                self.siril.set_image_pixeldata(np.ascontiguousarray(output))

            self.siril.log(f"{APP_TITLE}: spikes sent to Siril.")
            QMessageBox.information(
                self, APP_TITLE, "The full-resolution result was sent to Siril."
            )
        except Exception as exc:
            self.siril.log(f"{APP_TITLE} error: {exc}")
            QMessageBox.critical(self, APP_TITLE, f"Could not send the result:\n\n{exc}")
        finally:
            self.push_button.setEnabled(True)
            self.push_button.setText(self.SEND_LABEL)

    def on_push_failed(self, message: str) -> None:
        self.siril.log(f"{APP_TITLE} error: {message}")
        QMessageBox.critical(
            self, APP_TITLE, f"Could not compute the result:\n\n{message}"
        )
        self.push_button.setEnabled(True)
        self.push_button.setText(self.SEND_LABEL)


def main() -> int:
    siril = s.SirilInterface()
    try:
        siril.connect()
        siril.cmd("requires", "1.4.0")

        # Siril 1.4 runs scripts in their own process, so this script always
        # owns the Qt event loop.
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)

        window = TelescopeSpikesWindow(siril)
        window.show()
        window.raise_()
        window.activateWindow()

        return app.exec()

    except Exception as exc:
        message = f"{exc}\n\n{traceback.format_exc()}"
        try:
            siril.error_messagebox(APP_TITLE, message[:1000])
        except Exception:
            print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
