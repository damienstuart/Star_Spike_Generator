"""Tests of star detection, spike rendering, masks and image handling."""

from __future__ import annotations

import numpy as np
import pytest

from support import tsp, starfield

# A single star in the middle of a blank canvas.
CANVAS = 401
CENTER = 200.0
LEVEL = 0.3


# Patterns of SPIKE_PATTERNS, and a single arm.
PATTERNS = [key for key, _label in tsp.SPIKE_PATTERNS]
ONE_ARM = tsp.SpikeArms(np.array([0.0]), np.array([1.0]))


def single_star_spikes(
    pattern: str | tsp.SpikeArms = "4",
    angle: float = 0.0,
    width: float = 2.0,
    length: float = 150.0,
    secondary_length_ratio: float = 1.0,
    position: tuple[float, float] = (CENTER, CENTER),
) -> np.ndarray:
    """Green channel of the spike layer for one fully selected star."""
    row, column = position
    emitter = (row, column, LEVEL, np.full(3, LEVEL, np.float32), 50.0, 1.0)
    arms = (
        pattern
        if isinstance(pattern, tsp.SpikeArms)
        else tsp.spike_pattern_arms(pattern, secondary_length_ratio)
    )
    canvas = tsp.draw_point_emitter_spikes(
        (CANVAS, CANVAS, 3), [emitter], length, width, angle, arms=arms
    )
    return canvas[..., 1]


def sample(canvas: np.ndarray, direction_degrees: float, distance: float) -> float:
    """Canvas value at ``distance`` from the star, counter-clockwise from +x."""
    theta = np.deg2rad(direction_degrees)
    row = int(round(CENTER - distance * np.sin(theta)))
    column = int(round(CENTER + distance * np.cos(theta)))
    return float(canvas[row, column])


def arm_extent(canvas: np.ndarray, direction_degrees: float) -> int:
    """Distance of the farthest lit pixel along one direction."""
    distances = np.arange(1, int(CENTER) - 1)
    lit = [sample(canvas, direction_degrees, d) > 1e-4 for d in distances]
    return int(distances[lit].max())


@pytest.fixture(scope="module")
def field():
    """A full-resolution star field, its catalog and selection weights."""
    image = starfield(1200, 1600, 600, seed=11)
    catalog = tsp.DetectedStars(image)
    weights = catalog.selection_weights(20.0, 10.0)
    return image, catalog, weights


# ----- spike geometry ---------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 30.0])
@pytest.mark.parametrize("spike_count", [4, 6, 8])
def test_arms_are_evenly_spaced_from_the_spike_angle(spike_count, angle):
    canvas = single_star_spikes(str(spike_count), angle)
    spacing = 360.0 / spike_count
    for arm in range(spike_count):
        assert sample(canvas, angle + arm * spacing, 80) > 0.02
        assert sample(canvas, angle + (arm + 0.5) * spacing, 80) == 0.0


def test_angles_turn_counter_clockwise():
    canvas = single_star_spikes(ONE_ARM, angle=90.0)
    above = canvas[int(CENTER) - 50, int(CENTER)]
    below = canvas[int(CENTER) + 50, int(CENTER)]
    assert above > 0.02 and below == 0.0


@pytest.mark.parametrize("width", [0.0, 2.0])
def test_alternating_arms_use_the_secondary_length(width):
    canvas = single_star_spikes("8", 0.0, width, length=160.0, secondary_length_ratio=0.5)
    primary = [arm_extent(canvas, arm * 45.0) for arm in range(0, 8, 2)]
    alternate = [arm_extent(canvas, arm * 45.0) for arm in range(1, 8, 2)]
    assert all(155 <= extent <= 160 for extent in primary), primary
    assert all(abs(extent / 159 - 0.5) < 0.02 for extent in alternate), alternate


@pytest.mark.parametrize("width", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("pattern", PATTERNS)
def test_arms_meet_no_brighter_than_a_single_arm(pattern, width):
    arms = tsp.spike_pattern_arms(pattern, 0.6)
    brightest_arm = max(
        single_star_spikes(
            tsp.SpikeArms(np.array([direction]), np.array([ratio])), 13.0, width
        ).max()
        for direction, ratio in zip(arms.directions, arms.length_ratios)
    )
    all_arms = single_star_spikes(arms, 13.0, width).max()
    assert all_arms <= brightest_arm * (1 + 1e-6)


# Star centers on, between and off pixel centers.
SUBPIXEL_POSITIONS = [
    (CENTER, CENTER),
    (CENTER + 0.5, CENTER + 0.5),
    (CENTER + 0.25, CENTER),
    (CENTER, CENTER + 0.37),
    (CENTER + 0.13, CENTER + 0.71),
    (CENTER + 0.618, CENTER + 0.302),
]


@pytest.mark.parametrize("width", [0.0, 0.5, 2.0, 5.0])
@pytest.mark.parametrize("pattern", PATTERNS)
def test_spike_light_does_not_depend_on_angle_or_position(pattern, width):
    totals = [
        single_star_spikes(pattern, angle, width, position=position).sum()
        for angle in (0.0, 5.0, 10.0, 22.5, 30.0, 37.0, 45.0, 60.0, 77.0)
        for position in SUBPIXEL_POSITIONS
    ]
    assert max(totals) / min(totals) < 1.01


@pytest.mark.parametrize("width", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("angle", [0.0, 10.0, 30.0, 45.0])
def test_cross_profiles_carry_the_line_width(angle, width):
    for line_width in (1.0, 0.25):
        offsets, values = tsp.spike_cross_profile(line_width, width * line_width, np.deg2rad(angle))
        spacing = offsets[1] - offsets[0]
        total = spacing * (2.0 * values.sum() - values[0])
        assert total == pytest.approx(line_width, rel=1e-6)
        assert values[-1] == 0.0


# ----- star selection ------------------------------------------------------------------


def test_stars_at_the_minimum_diameter_get_full_weight(field):
    _image, catalog, _weights = field
    original = catalog.diameters
    try:
        catalog.diameters = np.array([0.0, 50.0, 60.0, 61.0, 80.0, 99.0, 100.0, 140.0])
        weights = catalog.selection_weights(min_diameter=100.0, feather=40.0)
    finally:
        catalog.diameters = original
    assert weights[0] == 0.0  # background label
    assert weights[1] == 0.0 and weights[2] == 0.0  # at or below minimum - feather
    assert 0.0 < weights[3] < weights[4] < weights[5] < 1.0  # fading in
    assert weights[6] == 1.0 and weights[7] == 1.0  # at or above the minimum


@pytest.mark.parametrize("preview_side", [1200, 800, 400])
def test_every_preview_resolution_selects_the_same_stars(field, preview_side):
    image, catalog, weights = field
    preview = tsp.resize_preview(image, preview_side)
    full_emitters = catalog.emitters(weights, image.shape[:2])
    preview_emitters = catalog.emitters(weights, preview.shape[:2])
    assert len(full_emitters) > 50
    assert len(preview_emitters) == len(full_emitters)
    row_factor = tsp.coordinate_factor(image.shape[0], preview.shape[0])
    column_factor = tsp.coordinate_factor(image.shape[1], preview.shape[1])
    for full, scaled in zip(full_emitters, preview_emitters):
        assert scaled[0] == pytest.approx(full[0] * row_factor)
        assert scaled[1] == pytest.approx(full[1] * column_factor)
        assert scaled[2] == full[2] and scaled[4] == full[4] and scaled[5] == full[5]


@pytest.mark.parametrize("width", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("pattern", ["4", "8", "jwst", "roman"])
@pytest.mark.parametrize("preview_side", [800, 400])
def test_preview_spikes_carry_the_light_of_full_resolution(
    field, preview_side, pattern, width
):
    """
    A reduced preview's spike layer carries the light of the full-resolution
    spike layer. Each star's own junction keeps taking the brighter value,
    so strongly reduced previews of thin 8-spike patterns keep a few percent
    less light there; in the blended image the star's core covers it (see
    test_previews_add_the_brightness_of_full_resolution).
    """
    image, catalog, weights = field
    preview = tsp.resize_preview(image, preview_side)
    scale = preview.shape[1] / image.shape[1]
    settings = dict(arms=tsp.spike_pattern_arms(pattern, 0.7))
    full_light = tsp.draw_point_emitter_spikes(
        image.shape, catalog.emitters(weights, image.shape[:2]), 300.0, width, 17.0, **settings
    ).sum()
    preview_light = tsp.draw_point_emitter_spikes(
        preview.shape,
        catalog.emitters(weights, preview.shape[:2]),
        300.0,
        width,
        17.0,
        render_scale=scale,
        **settings,
    ).sum()
    ratio = preview_light / (full_light * scale * scale)
    assert 0.95 <= ratio <= 1.02


def block_average(image: np.ndarray, factor: int) -> np.ndarray:
    rows, columns, channels = image.shape
    blocks = image.reshape(rows // factor, factor, columns // factor, factor, channels)
    return blocks.mean(axis=(1, 3))


@pytest.mark.parametrize("width", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("pattern", ["4", "8", "jwst", "roman"])
@pytest.mark.parametrize("factor", [2, 4])
def test_previews_add_the_brightness_of_full_resolution(field, factor, pattern, width):
    """
    The brightness spikes add to a reduced preview matches the brightness
    they add at full resolution, averaged down to the preview size.
    """
    image, catalog, weights = field
    settings = dict(
        weights=weights,
        strength=0.5,
        length=300.0,
        width=width,
        angle=17.0,
        pattern=pattern,
        secondary_length_ratio=0.7,
    )
    full_result, _selection = tsp.render_spikes(image, catalog, **settings)
    preview = tsp.resize_preview(image, image.shape[1] // factor)
    assert preview.shape[:2] == (image.shape[0] // factor, image.shape[1] // factor)
    preview_result, _selection = tsp.render_spikes(
        preview, catalog, render_scale=1.0 / factor, **settings
    )
    expected = block_average(full_result - image, factor).sum()
    added = (preview_result - preview).sum()
    assert added / expected == pytest.approx(1.0, abs=0.02)


def test_overlap_width_of_a_box_profile_is_its_width():
    offsets = np.linspace(0.0, 3.0, 3001)
    box = (offsets <= 1.5).astype(float)
    assert tsp.overlap_width(offsets, box) == pytest.approx(3.0, rel=2e-3)


def test_preview_overlap_gain():
    def gain(render_scale, width):
        angles = np.deg2rad([17.0, 62.0])
        line_width, sigma = render_scale, width * render_scale
        extent = max(tsp.spike_cross_extent(line_width, sigma, theta) for theta in angles)
        profiles = [
            tsp.spike_cross_profile(line_width, sigma, theta, extent=extent)
            for theta in angles
        ]
        return tsp.preview_overlap_gain(
            render_scale, width, angles, profiles[0][0], [values for _offsets, values in profiles]
        )

    assert gain(1.0, 0.0) == 0.0  # full resolution renders as before
    assert 0.0 < gain(0.5, 0.0) < gain(0.25, 0.0) < gain(0.2, 0.0) < 1.0
    assert gain(0.25, 0.0) > 0.5  # thin lines are drawn much wider
    assert gain(0.5, 5.0) < 0.02  # wide lines are already resolved


# ----- rendering ---------------------------------------------------------------------


def render(image, catalog, blocked_mask=None, render_scale=1.0):
    return tsp.render_spikes(
        image,
        catalog,
        catalog.selection_weights(min_diameter=20.0, feather=10.0),
        strength=0.8,
        length=300.0,
        width=2.0,
        angle=0.0,
        pattern="4",
        render_scale=render_scale,
        blocked_mask=blocked_mask,
    )


def test_spikes_only_brighten_the_image(field):
    image, catalog, _weights = field
    result, _selection = render(image, catalog)
    assert result.shape == image.shape and result.dtype == np.float32
    assert (result >= image).all() and result.max() <= 1.0
    assert (result > image).sum() > 10_000


def test_pixels_without_spikes_are_unchanged(field):
    image, catalog, weights = field
    result, _selection = render(image, catalog)
    spikes = tsp.draw_point_emitter_spikes(
        image.shape, catalog.emitters(weights, image.shape[:2]), 300.0, 2.0, 0.0
    )
    untouched = spikes.max(axis=2) == 0.0
    assert untouched.mean() > 0.25
    assert np.array_equal(result[untouched], image[untouched])


def test_blocked_pixels_are_returned_unchanged(field):
    image, catalog, _weights = field
    blocked = np.zeros(image.shape[:2], np.float32)
    blocked[:, :800] = 1.0
    result, selection = render(image, catalog, blocked)
    assert np.array_equal(result[:, :800], image[:, :800])
    assert (result[:, 800:] > image[:, 800:]).any()
    assert selection[:, :800].max() == 0.0


def test_a_fully_blocked_image_is_unchanged(field):
    image, catalog, _weights = field
    result, _selection = render(image, catalog, np.ones(image.shape[:2], np.float32))
    assert np.array_equal(result, image)


def test_mono_images_get_spikes():
    image = starfield(600, 800, 300, seed=4, channels=1)
    result, _selection = render(image, tsp.DetectedStars(image))
    assert result.shape == image.shape
    assert (result > image).sum() > 1_000


# ----- masks -------------------------------------------------------------------------


def test_no_strokes_means_no_mask(qapp):
    assert tsp.rasterize_mask((), (10, 10), 1.0) is None


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_mask_strokes_replay_in_order_at_any_scale(qapp, scale):
    strokes = (
        tsp.MaskStroke("lasso", ((100, 100), (500, 100), (500, 500), (100, 500))),
        tsp.MaskStroke("brush", ((100, 300), (500, 300)), erase=True, diameter=40),
        tsp.MaskStroke("brush", ((700, 300),), diameter=60),
    )
    size = int(800 * scale)
    mask = tsp.rasterize_mask(strokes, (size, size), scale)

    def at(x, y):
        return mask[int(y * scale), int(x * scale)]

    assert at(200, 200) == 1.0 and at(200, 400) == 1.0  # lasso
    assert at(300, 300) == 0.0 and at(300, 315) == 0.0  # erased by the brush
    assert at(300, 330) == 1.0  # beyond the 20 px brush radius
    assert at(700, 300) == 1.0 and at(700, 335) == 0.0  # 30 px brush dot
    assert at(600, 600) == 0.0  # never painted


# ----- image handling -------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape, layout",
    [((5, 7), "HW"), ((5, 7, 1), "HWC"), ((5, 7, 3), "HWC"), ((3, 5, 7), "CHW")],
)
def test_image_layouts_round_trip(shape, layout):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    hwc, detected = tsp.canonical_hwc(data)
    assert detected == layout and hwc.shape[:2] == (5, 7)
    assert np.array_equal(tsp.restore_layout(hwc, detected), data)


def test_untouched_float_pixels_keep_out_of_range_values():
    raw = np.array(
        [[[1.5, -0.2, 0.5], [0.2, 0.3, 0.4]], [[0.9, 0.95, 1.2], [0.1, 0.1, 0.1]]],
        dtype=np.float32,
    )
    base, scale = tsp.normalize_image(raw)
    result = base.copy()
    result[1, 1] += 0.25
    output = tsp.apply_effect_delta(raw, base, result, scale)
    assert output.dtype == np.float32
    untouched = np.ones(raw.shape[:2], bool)
    untouched[1, 1] = False
    assert np.array_equal(output[untouched], raw[untouched])
    assert np.allclose(output[1, 1], raw[1, 1] + 0.25)


def test_integer_images_stay_integer_and_clip_at_white():
    raw = np.array([[[1000, 2000, 3000], [65000, 65000, 65000]]], dtype=np.uint16)
    base, scale = tsp.normalize_image(raw)
    result = base.copy()
    result[0, 1] = 1.0
    result[0, 0] += 0.01
    output = tsp.apply_effect_delta(raw, base, result, scale)
    assert output.dtype == np.uint16
    assert (output[0, 1] == 65535).all()
    expected = raw[0, 0].astype(np.float64) + 0.01 * 65535
    assert np.abs(output[0, 0] - expected).max() <= 1
