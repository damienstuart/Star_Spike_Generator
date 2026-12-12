"""Tests of Catalog brightness: catalog search, star measurement and the window."""

from __future__ import annotations

import os

import numpy as np
import pytest

from support import (
    GALAXY_CENTER,
    LARGE_SCENE,
    SMALL_SCENE,
    SolvedFakeSiril,
    catalog_starfield,
    flux_magnitude,
    tsp,
)

LOCALGAIA_HEADER = "ra,dec,pmra,pmdec,mag,teff,source_id\n"


@pytest.fixture(scope="module")
def sky():
    """A catalog star field, its catalog and the catalog stars built from it."""
    image, stars = catalog_starfield(*SMALL_SCENE)
    rows, columns, magnitudes = stars.T
    catalog = tsp.CatalogStars(image, columns + 0.5, rows + 0.5, magnitudes)
    return image, stars, catalog


def galaxy_position(shape) -> tuple[float, float]:
    return GALAXY_CENTER[0] * shape[0], GALAXY_CENTER[1] * shape[1]


def blank_image(height: int = 200, width: int = 200, level: float = 0.05) -> np.ndarray:
    return np.full((height, width, 3), level, dtype=np.float32)


def add_star(image, row, column, amplitude=0.5, sigma=2.0, tint=(1.0, 1.0, 1.0)) -> None:
    yy, xx = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    profile = amplitude * np.exp(-((yy - row) ** 2 + (xx - column) ** 2) / (2 * sigma * sigma))
    image += profile[..., None].astype(np.float32) * np.array(tint, np.float32)


# ----- catalog search ------------------------------------------------------------------


def test_catalog_csv_columns_are_read(tmp_path):
    path = tmp_path / "stars.csv"
    path.write_text(
        LOCALGAIA_HEADER
        + "150.1,20.2,1.0,-2.0,9.5,5600,\n"
        + "150.3,,1.0,-2.0,9.7,5600,\n"  # no declination: skipped
        + "150.4,20.5,1.0,-2.0,10.25,,\n"
    )
    ra, dec, magnitudes = tsp.read_catalog_csv(str(path))
    assert ra.tolist() == [150.1, 150.4]
    assert dec.tolist() == [20.2, 20.5]
    assert magnitudes.tolist() == [9.5, 10.25]


def test_catalog_csv_with_other_columns_is_rejected(tmp_path):
    path = tmp_path / "stars.csv"
    path.write_text("name,raj2000,dej2000,vmag\nHR 1,150.1,20.2,4.5\n")
    with pytest.raises(tsp.CatalogUnavailable, match="unexpected columns"):
        tsp.read_catalog_csv(str(path))


def solved_siril(tmp_path, **options) -> SolvedFakeSiril:
    image, stars = catalog_starfield(*SMALL_SCENE)
    workdir = tmp_path / "workdir"
    workdir.mkdir(exist_ok=True)
    return SolvedFakeSiril(np.flipud(image), stars, workdir, **options)


def test_catalog_search_runs_as_a_command_script(tmp_path):
    siril = solved_siril(tmp_path)
    ra, _dec, magnitudes = tsp.search_catalog(siril, 11.0)
    expected = siril.stars[siril.stars[:, 2] <= 11.0]
    assert ra.size == len(expected)
    assert np.allclose(np.sort(magnitudes), np.sort(expected[:, 2]), atol=1e-4)
    # One command script, which leaves Siril's display untouched.
    assert len(siril.commands) == 1 and siril.commands[0][0].startswith("@")
    assert not siril.markers_shown and not siril.annotations_on
    assert os.listdir(siril.workdir) == []


def test_catalog_search_without_command_scripts_clears_its_markers(tmp_path):
    siril = solved_siril(tmp_path, script_mode=False)
    ra, _dec, _magnitudes = tsp.search_catalog(siril, 11.0)
    assert ra.size > 0
    search = siril.commands[1]
    assert search[:3] == ("conesearch", "11", "-cat=localgaia")
    assert os.path.isabs(search[3][len("-out="):])
    assert siril.commands[2] == ("show", "-clear")
    assert not siril.markers_shown
    assert os.listdir(siril.workdir) == []


def test_catalog_search_works_when_markers_cannot_be_cleared(tmp_path):
    siril = solved_siril(tmp_path, script_mode=False, show_fails=True)
    ra, _dec, _magnitudes = tsp.search_catalog(siril, 11.0)
    assert ra.size > 0


def test_catalog_results_go_to_the_working_directory_from_a_path_with_spaces(
    tmp_path, monkeypatch
):
    siril = solved_siril(tmp_path)
    spaced = tmp_path / "temp folder"
    spaced.mkdir()
    monkeypatch.setattr(tsp.tempfile, "mkdtemp", lambda prefix="": str(spaced))
    ra, _dec, _magnitudes = tsp.search_catalog(siril, 11.0)
    assert ra.size > 0
    script = siril.commands[0][0]
    assert script.startswith("@") and " " in script
    assert os.listdir(siril.workdir) == []


def test_missing_local_catalog_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(tsp, "CATALOG_FILE_WAIT", 0.3)
    siril = solved_siril(tmp_path, catalog_installed=False)
    with pytest.raises(tsp.CatalogUnavailable, match="local Gaia catalog"):
        tsp.search_catalog(siril, 13.0)


def test_only_stars_on_the_image_are_placed(tmp_path):
    siril = solved_siril(tmp_path)
    x, y, magnitudes = tsp.catalog_star_positions(siril, 13.0, (siril.height, siril.width))
    on_image = siril.stars[
        (siril.stars[:, 0] >= 0)
        & (siril.stars[:, 0] < siril.height)
        & (siril.stars[:, 1] >= 0)
        & (siril.stars[:, 1] < siril.width)
        & (siril.stars[:, 2] <= 13.0)
    ]
    assert magnitudes.size == len(on_image)
    assert ((x >= 0) & (x <= siril.width) & (y >= 0) & (y <= siril.height)).all()


def test_plate_solved_images_are_recognized(tmp_path):
    shape = (900, 1200)
    assert tsp.image_plate_solved(solved_siril(tmp_path), shape)

    class Unsolved:
        def pix2radec(self, x, y):
            raise ValueError("Siril image is not plate solved")

    assert not tsp.image_plate_solved(Unsolved(), shape)
    assert not tsp.image_plate_solved(object(), shape)


# ----- placing and measuring catalog stars ----------------------------------------------


def test_catalog_stars_sit_on_their_catalog_positions(sky):
    _image, stars, catalog = sky
    # Every kept star is at its own catalog position.
    by_position = {(round(r, 6), round(c, 6)) for r, c, _m in stars}
    kept = {(round(r, 6), round(c, 6)) for r, c in zip(catalog.rows, catalog.columns)}
    assert kept <= by_position
    assert len(kept) > 0.95 * len(stars)


def test_flipped_plate_solution_frame_is_detected(sky):
    image, stars, catalog = sky
    rows, columns, magnitudes = stars.T
    flipped = tsp.CatalogStars(image, columns + 0.5, image.shape[0] - (rows + 0.5), magnitudes)
    assert np.allclose(flipped.rows, catalog.rows, rtol=0.0, atol=1e-9)
    assert np.array_equal(flipped.columns, catalog.columns)


def test_catalog_that_does_not_line_up_is_rejected(sky):
    image, stars, _catalog = sky
    rows, columns, magnitudes = stars.T
    with pytest.raises(tsp.CatalogUnavailable, match="don't line up"):
        tsp.CatalogStars(image, columns + 37.5, rows + 0.5, magnitudes)


def test_unresolved_pair_gets_one_set_of_spikes():
    image = blank_image()
    add_star(image, 60.0, 60.0, amplitude=0.6, sigma=2.5)
    add_star(image, 61.2, 61.0, amplitude=0.4, sigma=2.5)
    add_star(image, 140.0, 60.0, amplitude=0.6, sigma=2.5)
    add_star(image, 140.0, 100.0, amplitude=0.4, sigma=2.5)
    rows = np.array([60.0, 61.2, 140.0, 140.0])
    columns = np.array([60.0, 61.0, 60.0, 100.0])
    magnitudes = np.array([9.0, 9.5, 9.0, 9.5])
    catalog = tsp.CatalogStars(image, columns + 0.5, rows + 0.5, magnitudes)
    kept = sorted(zip(catalog.rows.tolist(), catalog.columns.tolist(), catalog.magnitudes.tolist()))
    assert len(kept) == 3
    assert kept[0][:2] == (60.0, 60.0)
    assert kept[0][2] == pytest.approx(flux_magnitude(9.0, 9.5))
    # The pair 40 px apart keeps both stars and their own magnitudes.
    assert kept[1] == (140.0, 60.0, 9.0) and kept[2] == (140.0, 100.0, 9.5)


def test_stars_are_measured_against_their_local_background():
    dark = blank_image(level=0.0)
    add_star(dark, 100.0, 100.0, amplitude=0.4, sigma=2.0)
    on_nebula = blank_image(level=0.0)
    on_nebula += np.array([0.4, 0.12, 0.16], np.float32)  # red nebulosity
    add_star(on_nebula, 100.0, 100.0, amplitude=0.4, sigma=2.0)
    alone = tsp.measure_catalog_star(dark, 100.0, 100.0)
    nebula = tsp.measure_catalog_star(on_nebula, 100.0, 100.0)
    nebula_luminance = float(tsp.luminance(on_nebula[:1, :1])[0, 0])
    assert alone.peak_level == pytest.approx(0.4, abs=0.01)
    # The star's own peak, as a share of the headroom above the nebula.
    assert nebula.peak_level == pytest.approx(0.4 / (1.0 - nebula_luminance), abs=0.01)
    # The nebula's color doesn't tint the star.
    assert np.allclose(nebula.unit_color, 1.0, atol=0.02)
    assert nebula.core_radius == pytest.approx(alone.core_radius, abs=0.3)


def test_large_stars_are_measured_outside_their_halo():
    image = blank_image(300, 300, level=0.0)
    add_star(image, 150.0, 150.0, amplitude=1.6, sigma=9.0)
    measurement = tsp.measure_catalog_star(np.clip(image, 0.0, 1.0), 150.0, 150.0)
    assert measurement.peak_level > 0.98
    assert measurement.is_local_maximum and measurement.significance > 100


def test_saturated_cores_line_up_despite_slight_color_variation():
    """
    A saturated core's pixels vary by a fraction of a percent; the peak at
    the catalog position still counts as the star's brightest pixel, and a
    position on the halo beside the core does not.
    """
    image = blank_image(300, 300, level=0.1)
    add_star(image, 150.0, 150.0, amplitude=3.0, sigma=8.0)
    image = np.clip(image, 0.0, 1.0)
    columns = np.arange(image.shape[1], dtype=np.float32)
    plateau = image.min(axis=2) >= 1.0
    # Saturated pixels get slightly dimmer toward the left of the core.
    image[plateau] -= (0.001 * (180.0 - columns) / 60.0)[np.nonzero(plateau)[1], None].clip(0.0, None)
    at_star = tsp.measure_catalog_star(image, 150.0, 150.0)
    on_halo = tsp.measure_catalog_star(image, 150.0, 172.0)
    assert at_star.is_local_maximum and at_star.significance >= tsp.FRAME_CHECK_SIGNIFICANCE
    assert not on_halo.is_local_maximum


# ----- selection and spikes ---------------------------------------------------------------


def test_stars_at_the_magnitude_limit_get_full_weight(sky):
    _image, _stars, catalog = sky
    original = catalog.magnitudes
    try:
        catalog.magnitudes = np.array([8.0, 10.0, 10.1, 10.25, 10.4, 10.5, 11.0])
        weights = catalog.selection_weights(magnitude_limit=10.0, magnitude_fade=0.5)
        step = catalog.selection_weights(magnitude_limit=10.0, magnitude_fade=0.0)
    finally:
        catalog.magnitudes = original
    assert weights[0] == 1.0 and weights[1] == 1.0
    assert 1.0 > weights[2] > weights[3] > weights[4] > 0.0
    assert weights[5] == 0.0 and weights[6] == 0.0
    assert step.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def emitter_sizes(sky, **sizing) -> tuple[np.ndarray, np.ndarray]:
    """Spike length factors of the selected catalog stars, and their magnitudes."""
    image, _stars, catalog = sky
    weights = catalog.selection_weights(10.0, 0.5)
    emitters = catalog.emitters(weights, image.shape[:2], **sizing)
    selected = np.flatnonzero(weights > tsp.SELECTION_EPSILON)
    return np.array([emitter[4] for emitter in emitters]), catalog.magnitudes[selected]


def test_spike_length_follows_catalog_brightness(sky):
    sizes, magnitudes = emitter_sizes(sky)
    # The default, 40%, makes length follow the fifth root of brightness.
    expected = np.clip(
        10.0 ** (-0.4 * (magnitudes - magnitudes.min())), 2.0 ** -10, 1.0
    ) ** 0.2
    assert np.allclose(sizes, expected)
    assert sizes.max() == 1.0
    order = np.argsort(magnitudes)
    assert (np.diff(sizes[order]) <= 1e-12).all()


@pytest.mark.parametrize(
    "percent, exponent", [(0.0, 0.0), (40.0, 0.2), (100.0, 0.5), (-5.0, 0.0), (150.0, 0.5)]
)
def test_length_follows_brightness_sets_the_exponent(percent, exponent):
    assert tsp.catalog_length_exponent(percent) == pytest.approx(exponent)


def test_zero_length_follows_brightness_gives_equal_lengths(sky):
    sizes, _magnitudes = emitter_sizes(sky, length_exponent=0.0)
    assert (sizes == 1.0).all()


def test_full_length_follows_brightness_uses_the_square_root(sky):
    sizes, magnitudes = emitter_sizes(sky, length_exponent=tsp.catalog_length_exponent(100.0))
    flux_ratio = 10.0 ** (-0.4 * (magnitudes - magnitudes.min()))
    assert np.allclose(sizes, np.sqrt(flux_ratio))
    # A star 5 magnitudes fainter gets spikes a tenth as long.
    assert tsp.catalog_length_exponent(100.0) * -0.4 * 5.0 == pytest.approx(-1.0)


def test_far_fainter_stars_are_sized_at_the_floor():
    image = blank_image(400, 400)
    for row, column, level in ((100, 100, 0.9), (300, 300, 0.4)):
        image[row - 2:row + 3, column - 2:column + 3] = level
    # The second star is 10 magnitudes fainter than the first.
    catalog = tsp.CatalogStars(image, np.array([100.5, 300.5]), np.array([100.5, 300.5]), np.array([3.0, 13.0]))
    weights = np.ones(2)
    for exponent in (0.2, 0.5):
        sizes = [emitter[4] for emitter in catalog.emitters(weights, image.shape[:2], exponent)]
        assert sizes[0] == 1.0
        assert sizes[1] == pytest.approx((2.0 ** -10) ** exponent)


def test_steeper_length_falloff_shortens_fainter_stars_spikes(sky):
    image, _stars, catalog = sky
    weights = catalog.selection_weights(10.0, 0.5)
    kwargs = dict(strength=0.75, length=300.0, width=2.0, angle=0.0)
    light = {}
    for percent in (0.0, 40.0, 100.0):
        result, _selection = tsp.render_spikes(
            image, catalog, weights,
            sizing={"length_exponent": tsp.catalog_length_exponent(percent)}, **kwargs,
        )
        light[percent] = float((result - image).sum())
    assert light[0.0] > light[40.0] > light[100.0] > 0.0
    default, _selection = tsp.render_spikes(image, catalog, weights, **kwargs)
    explicit, _selection = tsp.render_spikes(
        image, catalog, weights,
        sizing={"length_exponent": tsp.catalog_length_exponent(40.0)}, **kwargs,
    )
    assert np.array_equal(default, explicit)


@pytest.mark.parametrize("preview_side", [800, 400])
def test_every_preview_resolution_selects_the_same_catalog_stars(sky, preview_side):
    image, _stars, catalog = sky
    weights = catalog.selection_weights(10.0, 0.5)
    preview = tsp.resize_preview(image, preview_side)
    full = catalog.emitters(weights, image.shape[:2])
    scaled = catalog.emitters(weights, preview.shape[:2])
    row_factor = tsp.coordinate_factor(image.shape[0], preview.shape[0])
    column_factor = tsp.coordinate_factor(image.shape[1], preview.shape[1])
    assert len(full) == len(scaled) > 50
    for a, b in zip(full, scaled):
        assert b[0] == pytest.approx(a[0] * row_factor)
        assert b[1] == pytest.approx(a[1] * column_factor)
        assert b[2] == a[2] and b[4] == a[4] and b[5] == a[5]


def test_the_galaxy_gets_no_spikes(sky):
    image, _stars, catalog = sky
    galaxy_row, galaxy_column = galaxy_position(image.shape)
    weights = catalog.selection_weights(12.0, 1.0)
    near_galaxy = [
        emitter
        for emitter in catalog.emitters(weights, image.shape[:2])
        if (emitter[0] - galaxy_row) ** 2 + (emitter[1] - galaxy_column) ** 2 < 60.0**2
    ]
    assert not near_galaxy
    # Detecting stars in the image picks the galaxy as its largest "star".
    detected = tsp.DetectedStars(image)
    largest = max(
        detected.emitters(detected.selection_weights(20.0, 10.0), image.shape[:2]),
        key=lambda emitter: emitter[4],
    )
    assert (largest[0] - galaxy_row) ** 2 + (largest[1] - galaxy_column) ** 2 < 10.0**2


def test_highlight_covers_selected_stars(sky):
    image, _stars, catalog = sky
    weights = catalog.selection_weights(10.0, 0.5)
    selection = catalog.pixel_selection(weights, image.shape[:2])
    selected = np.flatnonzero(weights > tsp.SELECTION_EPSILON)
    centers = selection[
        np.rint(catalog.rows[selected]).astype(int), np.rint(catalog.columns[selected]).astype(int)
    ]
    # A disc takes the larger weight where it overlaps a neighbor's.
    assert (centers >= weights[selected] - 1e-6).all()
    galaxy_row, galaxy_column = galaxy_position(image.shape)
    assert selection[int(galaxy_row), int(galaxy_column)] == 0.0
    assert 0.0 < (selection > 0).mean() < 0.1
    preview = tsp.resize_preview(image, 600)
    assert catalog.pixel_selection(weights, preview.shape[:2]).shape == preview.shape[:2]


def test_catalog_spikes_render_and_respect_the_mask(sky):
    image, _stars, catalog = sky
    weights = catalog.selection_weights(10.0, 0.5)
    blocked = np.zeros(image.shape[:2], np.float32)
    blocked[:, : image.shape[1] // 2] = 1.0
    result, selection = tsp.render_spikes(
        image, catalog, weights, strength=0.75, length=300.0, width=3.0, angle=0.0,
        blocked_mask=blocked,
    )
    half = image.shape[1] // 2
    assert np.array_equal(result[:, :half], image[:, :half])
    assert (result[:, half:] > image[:, half:]).sum() > 5_000
    assert selection[:, :half].max() == 0.0


# ----- the window -------------------------------------------------------------------------


@pytest.fixture
def solved(open_window):
    """A window on a plate-solved image with a local star catalog."""
    return open_window(catalog={})


def visible_rows(window) -> set[str]:
    form = window.selection_form
    return {
        label
        for label, control in (
            ("magnitude", window.magnitude_limit_control),
            ("fade", window.magnitude_fade_control),
            ("length", window.length_follows_brightness_control),
            ("diameter", window.min_diameter_control),
            ("feather", window.feather_control),
        )
        if form.isRowVisible(control)
    }


def test_catalog_brightness_is_used_on_plate_solved_images(solved):
    window = solved.window
    assert window.star_source() == "catalog"
    assert visible_rows(window) == {"magnitude", "fade", "length"}
    assert not window.star_source_note.isVisible()
    assert not solved.siril.markers_shown and not solved.siril.annotations_on
    assert "plate-solved" in window.input_note.text()
    stars = window.worker._star_sources["catalog"]
    expected = int(np.count_nonzero(stars.selection_weights(10.0, 0.5) > tsp.SELECTION_EPSILON))
    assert window.selection_count_label.text() == f"{expected} stars selected"
    # Stars are never detected in the image while the catalog is used.
    assert "image" not in window.worker._star_sources


def test_catalog_brightness_is_unavailable_without_a_plate_solution(driver):
    window = driver.window
    combo = window.star_source_combo
    assert window.star_source() == "image"
    assert visible_rows(window) == {"diameter", "feather"}
    assert not combo.model().item(combo.findData("catalog")).isEnabled()
    assert window.star_source_note.isVisible()
    assert "isn't plate-solved" in window.star_source_note.text()
    assert "stars-only" in window.input_note.text()
    # The saved choice stays Catalog brightness.
    assert window.current_settings()["star_source"] == "catalog"


def test_missing_local_catalog_falls_back_to_size_in_image(open_window, monkeypatch):
    monkeypatch.setattr(tsp, "CATALOG_FILE_WAIT", 0.3)
    driver = open_window(catalog={"catalog_installed": False})
    window = driver.window
    assert driver.wait_until(lambda: window.star_source() == "image")
    assert driver.wait_until(lambda: window.selection_count_label.text().endswith("selected"))
    assert "local Gaia catalog" in window.star_source_note.text()
    assert any("Catalog brightness is unavailable" in line for line in driver.siril.logs)
    assert not window.statusBar().currentMessage().startswith("Preview error")
    assert window.current_settings()["star_source"] == "catalog"


def test_switching_star_source_changes_the_stars(solved):
    window = solved.window
    catalog_preview = solved.refresh_preview()
    solved.choose_combo_data(window.star_source_combo, "image")
    assert visible_rows(window) == {"diameter", "feather"}
    assert window.current_settings()["star_source"] == "image"
    image_preview = solved.refresh_preview()
    assert not np.array_equal(catalog_preview, image_preview)
    solved.choose_combo_data(window.star_source_combo, "catalog")
    assert visible_rows(window) == {"magnitude", "fade", "length"}
    assert np.array_equal(solved.refresh_preview(), catalog_preview)


def test_length_follows_brightness_applies_to_catalog_brightness_only(solved):
    window = solved.window
    assert window.spike_parameters()["sizing"] == {"length_exponent": pytest.approx(0.2)}
    default_preview = solved.refresh_preview()
    window.length_follows_brightness_control.setValue(100.0)
    assert window.spike_parameters()["sizing"] == {"length_exponent": pytest.approx(0.5)}
    steep_preview = solved.refresh_preview()
    assert not np.array_equal(steep_preview, default_preview)
    # Fainter stars' spikes get shorter, so less spike light is added.
    assert steep_preview.sum() < default_preview.sum()
    solved.choose_combo_data(window.star_source_combo, "image")
    assert window.spike_parameters()["sizing"] == {}


def test_magnitude_limit_changes_the_selected_count(solved):
    window = solved.window
    solved.refresh_preview()
    before = int(window.selection_count_label.text().split()[0])
    window.magnitude_limit_control.setValue(8.0)
    solved.refresh_preview()
    after = int(window.selection_count_label.text().split()[0])
    assert 0 < after < before


def test_catalog_settings_are_saved(open_window):
    first = open_window(catalog={})
    first.window.magnitude_limit_control.setValue(8.5)
    first.window.magnitude_fade_control.setValue(1.0)
    first.window.length_follows_brightness_control.setValue(75.0)
    first.window.save_settings_button.click()
    first.process_events()
    first.window.close()
    second = open_window(catalog={})
    assert second.window.star_source() == "catalog"
    assert second.window.magnitude_limit_control.value() == 8.5
    assert second.window.magnitude_fade_control.value() == 1.0
    assert second.window.length_follows_brightness_control.value() == 75.0


@pytest.mark.parametrize("scene_size", [SMALL_SCENE, LARGE_SCENE])
def test_send_in_catalog_mode(open_window, scene_size):
    driver = open_window(scene_size, catalog={})
    window = driver.window
    window.push_button.click()
    assert driver.wait_until(lambda: driver.siril.pushed is not None)
    assert driver.siril.undo_labels == ["Star spikes"]

    # The result is the full-resolution render of the catalog stars.
    stars = window.worker._star_sources["catalog"]
    parameters = window.spike_parameters()
    assert parameters.pop("star_source") == "catalog"
    weights = stars.selection_weights(**parameters.pop("selection"))
    expected, _selection = tsp.render_spikes(window.base_full, stars, weights, **parameters)
    output = tsp.apply_effect_delta(window.raw_hwc, window.base_full, expected, window.scale)
    expected_siril = tsp.restore_layout(np.flipud(output), window.layout)
    assert np.array_equal(driver.siril.pushed, expected_siril)
    assert not np.array_equal(driver.siril.pushed, driver.siril.data)
