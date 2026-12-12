"""Tests of spike patterns and diffraction fringes."""

from __future__ import annotations

import numpy as np
import pytest

from support import tsp, starfield

CANVAS = 801
CENTER = 400.0
LEVEL = 0.5


def star_spikes(
    pattern: str = "4",
    angle: float = 0.0,
    width: float = 2.0,
    length: float = 300.0,
    secondary_length_ratio: float = 1.0,
    fringes: float = 0.0,
    fringe_spacing: float = 20.0,
    channels: int = 3,
    position: tuple[float, float] = (CENTER, CENTER),
    render_scale: float = 1.0,
    canvas: int = CANVAS,
) -> np.ndarray:
    """Spike layer for one fully selected star."""
    row, column = position
    emitter = (row, column, LEVEL, np.full(3, LEVEL, np.float32), 1.0, 1.0)
    return tsp.draw_point_emitter_spikes(
        (canvas, canvas, channels),
        [emitter],
        length,
        width,
        angle,
        arms=tsp.spike_pattern_arms(pattern, secondary_length_ratio),
        render_scale=render_scale,
        fringes=fringes,
        fringe_spacing=fringe_spacing,
    )


def along(canvas: np.ndarray, direction_degrees: float, distances: np.ndarray) -> np.ndarray:
    """Canvas values at ``distances`` from the star, counter-clockwise from +x."""
    theta = np.deg2rad(direction_degrees)
    rows = np.rint(CENTER - distances * np.sin(theta)).astype(int)
    columns = np.rint(CENTER + distances * np.cos(theta)).astype(int)
    return canvas[rows, columns]


def reach(values: np.ndarray, distances: np.ndarray) -> float:
    """Farthest distance with a lit value."""
    return float(distances[values > 1e-4].max())


# ----- pattern arms ------------------------------------------------------------------


def test_every_offered_pattern_has_arms():
    for key, _label in tsp.SPIKE_PATTERNS:
        arms = tsp.spike_pattern_arms(key, 0.5)
        assert arms.directions.size == arms.length_ratios.size > 0


def test_unknown_patterns_are_refused():
    with pytest.raises(ValueError):
        tsp.spike_pattern_arms("hexagon")


def test_jwst_arms():
    arms = tsp.spike_pattern_arms("jwst", 0.4)
    degrees = np.rad2deg(arms.directions)
    main = degrees[arms.length_ratios == 1.0]
    short = degrees[arms.length_ratios == 0.4]
    assert sorted(np.round(main, 6)) == [30.0, 90.0, 150.0, 210.0, 270.0, 330.0]
    assert sorted(np.round(short, 6)) == [0.0, 180.0]


def test_roman_arms_come_in_pairs_25_degrees_apart():
    arms = tsp.spike_pattern_arms("roman", 0.4)
    degrees = np.sort(np.rad2deg(arms.directions))
    expected = np.sort(
        np.concatenate([60.0 * np.arange(6) - 12.5, 60.0 * np.arange(6) + 12.5]) % 360.0
    )
    assert np.allclose(degrees, expected)
    assert np.all(arms.length_ratios == 1.0)  # Roman has no secondary spikes


def test_secondary_length_applies_only_to_secondary_patterns():
    for pattern in ("4", "roman"):
        assert np.all(tsp.spike_pattern_arms(pattern, 0.3).length_ratios == 1.0)
    for pattern in ("6", "8", "jwst"):
        assert np.any(tsp.spike_pattern_arms(pattern, 0.3).length_ratios == 0.3)
    assert set(tsp.SECONDARY_LENGTH_PATTERNS) == {"6", "8", "jwst"}


def test_smallest_arm_gap():
    for pattern, gap in (("4", 90.0), ("8", 45.0), ("jwst", 30.0), ("roman", 25.0)):
        arms = tsp.spike_pattern_arms(pattern)
        assert np.rad2deg(tsp.smallest_arm_gap(arms.directions)) == pytest.approx(gap)
    assert tsp.smallest_arm_gap(np.array([1.0])) == pytest.approx(2.0 * np.pi)


@pytest.mark.parametrize("angle", [0.0, 23.0])
@pytest.mark.parametrize("pattern", ["jwst", "roman"])
def test_rendered_arms_point_where_the_pattern_says(pattern, angle):
    canvas = star_spikes(pattern, angle, width=1.0)[..., 1]
    arms = tsp.spike_pattern_arms(pattern)
    degrees = np.sort(np.rad2deg(arms.directions) + angle)
    for direction in degrees:
        assert along(canvas, direction, np.array([100.0]))[0] > 0.02
    # Halfway between neighboring arms there is no spike.
    halfway = (degrees + np.diff(np.append(degrees, degrees[0] + 360.0)) / 2.0)
    for direction in halfway:
        assert along(canvas, direction, np.array([100.0]))[0] < 1e-3


def test_jwst_short_pair_uses_the_secondary_length():
    canvas = star_spikes("jwst", 0.0, width=0.0, length=300.0, secondary_length_ratio=0.4)[..., 1]
    distances = np.arange(1.0, 390.0)
    for direction in (0.0, 180.0):
        assert reach(along(canvas, direction, distances), distances) == pytest.approx(120.0, abs=3.0)
    for direction in (90.0, 270.0, 30.0, 150.0):
        assert reach(along(canvas, direction, distances), distances) == pytest.approx(300.0, abs=4.0)


def test_jwst_main_pair_is_vertical_at_angle_zero():
    canvas = star_spikes("jwst", 0.0, width=1.0, secondary_length_ratio=0.4)[..., 1]
    distances = np.array([200.0])
    assert along(canvas, 90.0, distances)[0] > 0.02
    assert along(canvas, 270.0, distances)[0] > 0.02
    assert along(canvas, 0.0, distances)[0] < 1e-4  # the short pair ends at 120 px


# ----- fringes -----------------------------------------------------------------------


@pytest.mark.parametrize("pattern", ["4", "jwst"])
def test_no_fringes_draws_smooth_spikes(pattern):
    smooth = star_spikes(pattern, 17.0, fringe_spacing=7.0)
    assert np.array_equal(smooth, star_spikes(pattern, 17.0, fringes=0.0, fringe_spacing=30.0))


@pytest.mark.parametrize("spacing", [6.0, 20.0])
@pytest.mark.parametrize("width", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("pattern", ["4", "jwst", "roman"])
def test_fringes_keep_the_light_of_every_channel(pattern, width, spacing):
    def light(fringes):
        return np.mean(
            [
                star_spikes(
                    pattern, angle, width, secondary_length_ratio=0.5, fringes=fringes,
                    fringe_spacing=spacing, position=(CENTER + 0.3, CENTER + 0.6),
                ).sum(axis=(0, 1))
                for angle in (0.0, 17.0, 45.0)
            ],
            axis=0,
        )

    smooth = light(0.0)
    for fringes in (0.5, 1.0):
        assert light(fringes) / smooth == pytest.approx(np.ones(3), abs=0.035)


def test_beads_are_spaced_by_the_fringe_spacing_in_green():
    canvas = star_spikes("4", 0.0, width=0.0, fringes=1.0, fringe_spacing=16.0)
    distances = np.arange(20.0, 260.0)
    green = along(canvas[..., 1], 0.0, distances)
    smooth = along(star_spikes("4", 0.0, width=0.0)[..., 1], 0.0, distances)
    beads = green / smooth - 1.0
    spectrum = np.abs(np.fft.rfft(beads))
    frequencies = np.fft.rfftfreq(beads.size)
    assert 1.0 / frequencies[np.argmax(spectrum[1:]) + 1] == pytest.approx(16.0, rel=0.03)
    assert beads.max() > 0.8 and beads.min() < -0.8  # deep beads at 100%


def test_red_spikes_reach_farther_than_blue():
    canvas = star_spikes("4", 0.0, width=0.0, length=300.0, fringes=1.0, canvas=CANVAS)
    distances = np.arange(1.0, 395.0)
    red, green, blue = (
        reach(along(canvas[..., channel], 0.0, distances), distances) for channel in range(3)
    )
    assert red == pytest.approx(300.0 * 650.0 / 550.0, abs=4.0)
    assert green == pytest.approx(300.0, abs=4.0)
    assert blue == pytest.approx(300.0 * 450.0 / 550.0, abs=4.0)


def test_partial_fringes_shift_colors_partly():
    scales = tsp.fringe_scales(0.5, 3)
    assert scales == pytest.approx([1.0 + (650 / 550 - 1) / 2, 1.0, 1.0 + (450 / 550 - 1) / 2])
    assert np.all(tsp.fringe_scales(0.0, 3) == 1.0)


def test_mono_images_get_beads_without_color_shift():
    mono = star_spikes("4", 0.0, width=0.0, fringes=1.0, fringe_spacing=16.0, channels=1)
    color = star_spikes("4", 0.0, width=0.0, fringes=1.0, fringe_spacing=16.0, channels=3)
    assert np.array_equal(mono[..., 0], color[..., 1])
    assert np.all(tsp.fringe_scales(1.0, 1) == 1.0)


def test_beads_finer_than_a_pixel_average_out():
    arms = np.deg2rad(np.array([0.0, 30.0, 45.0]))
    scales = tsp.fringe_scales(1.0, 3)
    sharp = tsp.fringe_depths(1.0, 20.0, 0.0, 1.0, arms, scales)
    assert np.all(sharp > 0.9)
    # Wide spikes blur the beads.
    blurred = tsp.fringe_depths(1.0, 20.0, 5.0, 1.0, arms, scales)
    assert np.all(blurred < 0.5 * sharp)
    # Beads 2 full-resolution pixels apart vanish in a quarter-size preview.
    preview = tsp.fringe_depths(1.0, 2.0, 0.0, 0.25, arms, scales)
    assert np.all(preview == 0.0)


@pytest.mark.parametrize("spacing", [4.0, 20.0])
@pytest.mark.parametrize("width", [0.0, 2.0])
@pytest.mark.parametrize("pattern", ["8", "jwst", "roman"])
@pytest.mark.parametrize("factor", [2, 4])
def test_fringed_previews_add_the_brightness_of_full_resolution(factor, pattern, width, spacing):
    image = starfield(1200, 1600, 600, seed=11)
    stars = tsp.DetectedStars(image)
    settings = dict(
        weights=stars.selection_weights(20.0, 10.0),
        strength=0.5,
        length=300.0,
        width=width,
        angle=17.0,
        pattern=pattern,
        secondary_length_ratio=0.6,
        fringes=1.0,
        fringe_spacing=spacing,
    )
    full, _selection = tsp.render_spikes(image, stars, **settings)
    preview = tsp.resize_preview(image, image.shape[1] // factor)
    result, _selection = tsp.render_spikes(preview, stars, render_scale=1.0 / factor, **settings)
    rows, columns, channels = image.shape
    expected = (
        (full - image)
        .reshape(rows // factor, factor, columns // factor, factor, channels)
        .mean(axis=(1, 3))
        .sum()
    )
    assert (result - preview).sum() / expected == pytest.approx(1.0, abs=0.035)
