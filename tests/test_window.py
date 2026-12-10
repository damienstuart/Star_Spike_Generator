"""End-to-end tests of the Star Spike Generator window, driven offscreen."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QComboBox,
    QFormLayout,
    QSlider,
)

from support import LARGE_SCENE, SMALL_SCENE, line, qimage_rgb

# Run a test with the preview at full size and at half size.
BOTH_PREVIEW_SCALES = pytest.mark.parametrize(
    "driver",
    [SMALL_SCENE, LARGE_SCENE],
    indirect=True,
    ids=["preview-full-size", "preview-half-size"],
)


# Lasso outline around the left half of the image, dragged past its edges
# as a user would, so the first and last rows are covered at any zoom.
def left_half_outline(driver):
    width = driver.viewer.source_image.width()
    height = driver.viewer.source_image.height()
    return [
        (-10, -10),
        (width / 2, -10),
        (width / 2, height + 10),
        (-10, height + 10),
        (-10, -8),
    ]


SQUARE = [(50, 50), (400, 50), (400, 300), (50, 300), (50, 52)]


# ----- defaults and layout -------------------------------------------------------------


def test_mask_starts_disabled_and_collapsed(driver):
    window = driver.window
    assert not window.mask_enabled_checkbox.isChecked()
    assert window.preview_mask is None
    assert not window.mask_section.is_expanded()
    assert not window.mask_section.content.isVisible()
    assert not window.mask_section.content.isEnabled()
    assert window.mask_enabled_checkbox.isVisible()


def test_selection_and_spike_sections_start_expanded(driver):
    assert driver.window.selection_section.is_expanded()
    assert driver.window.spikes_section.is_expanded()


def test_alternate_length_is_available_for_six_and_eight_spikes(driver):
    window = driver.window
    for count, available in ((4, False), (6, True), (8, True), (4, False)):
        driver.select_combo_data(window.spike_count_combo, count)
        assert window.alternate_length_control.isEnabled() == available
        assert window.alternate_length_label.isEnabled() == available


def test_every_control_has_a_tooltip(driver):
    controls = driver.window.findChildren((QAbstractButton, QComboBox, QAbstractSpinBox, QSlider))
    missing = [
        f"{type(control).__name__} {getattr(control, 'text', lambda: '')()!r}"
        for control in controls
        if not control.toolTip().strip()
    ]
    assert not missing


def test_every_row_label_has_a_tooltip(driver):
    missing = []
    for form in driver.window.findChildren(QFormLayout):
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if item is not None and item.widget() is not None:
                if not item.widget().toolTip().strip():
                    missing.append(item.widget().text())
    assert not missing


def test_slider_tooltips_explain_double_click_reset(driver):
    tooltip = driver.window.min_diameter_control.slider.toolTip()
    assert "Double-click the slider to reset it to 100 px" in tooltip


def test_control_panel_fits_the_expanded_mask_section(driver):
    driver.window.mask_section.set_expanded(True)
    driver.process_events()
    panel = driver.window.mask_section.parentWidget()
    viewport = panel.parentWidget()
    assert viewport.width() >= panel.minimumSizeHint().width()


# ----- spikes ------------------------------------------------------------------------


def test_spikes_are_always_on(driver):
    driver.window.min_diameter_control.setValue(15)
    assert not np.array_equal(driver.refresh_preview(), driver.window.preview_base)


def strongly_green_pixels(image) -> int:
    rgb = qimage_rgb(image).astype(int)
    return int(((rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])) > 80).sum())


def test_highlight_tints_selected_stars_green(driver):
    window = driver.window
    window.min_diameter_control.setValue(15)
    driver.refresh_preview()
    assert strongly_green_pixels(window._processed_image) == 0
    window.highlight_checkbox.setChecked(True)
    driver.refresh_preview()
    assert strongly_green_pixels(window._processed_image) > 500


def test_reset_restores_defaults_but_keeps_the_painted_mask(driver):
    window = driver.window
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(SQUARE)
    strokes = window.mask_strokes
    window.width_control.setValue(5.0)
    window.min_diameter_control.setValue(15)
    driver.select_combo_data(window.spike_count_combo, 8)
    window.highlight_checkbox.setChecked(True)
    window.reset_button.click()
    driver.process_events()
    assert window.width_control.value() == 2.0
    assert window.min_diameter_control.value() == 100
    assert window.spike_count_combo.currentData() == 4
    assert not window.highlight_checkbox.isChecked()
    assert not window.mask_enabled_checkbox.isChecked()
    assert not window.mask_section.is_expanded()
    assert window.mask_strokes == strokes


# ----- mask: enabling --------------------------------------------------------------------


def test_enabling_the_mask_opens_its_section(driver):
    driver.enable_mask()
    assert driver.window.mask_section.is_expanded()
    assert driver.window.mask_section.content.isEnabled()


def test_disabling_the_mask_keeps_but_ignores_the_painted_areas(driver):
    window = driver.window
    window.min_diameter_control.setValue(15)
    driver.enable_mask()
    driver.select_combo_data(window.mask_mode_combo, "include")
    window.lasso_button.click()
    driver.drag(SQUARE)
    strokes = window.mask_strokes
    window.brush_button.click()

    window.mask_enabled_checkbox.setChecked(False)
    driver.process_events()
    assert window.preview_mask is None
    assert window.mask_strokes == strokes
    assert driver.viewer.tool == "pan" and window.pan_button.isChecked()
    # Include mode no longer applies, so the whole image gets spikes.
    assert not np.array_equal(driver.refresh_preview(), window.preview_base)

    driver.enable_mask()
    assert window.preview_mask is not None and window.preview_mask[100, 100] == 0.0


def test_mask_shortcuts_do_nothing_while_the_mask_is_off(driver):
    window = driver.window
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(SQUARE)
    window.mask_enabled_checkbox.setChecked(False)
    driver.process_events()
    state = driver.mask_state()
    size = window.brush_size_control.value()
    driver.key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    driver.key(Qt.Key.Key_BracketRight)
    assert driver.mask_state() == state
    assert window.brush_size_control.value() == size


def test_choosing_a_tool_leaves_the_overlay_setting_alone(driver):
    window = driver.window
    driver.enable_mask()
    window.brush_button.click()
    assert driver.viewer.tool == "brush"
    assert not window.show_mask_checkbox.isChecked() and not driver.viewer.mask_visible
    window.lasso_button.click()
    assert not window.show_mask_checkbox.isChecked()
    window.show_mask_checkbox.setChecked(True)
    window.pan_button.click()
    window.brush_button.click()
    assert window.show_mask_checkbox.isChecked()


# ----- mask: painting ----------------------------------------------------------------------


@BOTH_PREVIEW_SCALES
def test_brush_strokes_are_stored_in_full_resolution_pixels(driver):
    window, scale = driver.window, driver.scale
    driver.enable_mask()
    window.brush_button.click()
    window.brush_size_control.setValue(60)
    assert driver.viewer.brush_diameter == pytest.approx(60 * scale)

    driver.drag(line((100, 100), (300, 100)))
    assert len(window.mask_strokes) == 1
    stroke = window.mask_strokes[0]
    assert stroke.kind == "brush" and not stroke.erase and stroke.diameter == 60
    x0, y0 = stroke.points[0]
    assert abs(x0 - 100 / scale) < 2 / scale and abs(y0 - 100 / scale) < 2 / scale

    mask = window.preview_mask
    assert mask[100, 200] == 1.0 and mask[100, 120] == 1.0
    assert mask[300, 200] == 0.0 and mask[100, 400] == 0.0
    half_width = 30 * scale
    assert mask[int(100 + half_width - 2), 200] == 1.0
    assert mask[int(100 + half_width + 3), 200] == 0.0


@BOTH_PREVIEW_SCALES
def test_option_drag_erases_and_undo_reverts(driver):
    window = driver.window
    driver.enable_mask()
    window.brush_button.click()
    window.brush_size_control.setValue(60)
    driver.drag(line((100, 100), (300, 100)))
    driver.drag(line((200, 40), (200, 160)), Qt.KeyboardModifier.AltModifier)
    assert len(window.mask_strokes) == 2 and window.mask_strokes[1].erase
    assert window.preview_mask[100, 200] == 0.0 and window.preview_mask[100, 120] == 1.0

    driver.key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(window.mask_strokes) == 1 and window.preview_mask[100, 200] == 1.0
    window.undo_mask_button.click()
    assert window.mask_strokes == () and window.preview_mask is None
    assert not window.undo_mask_button.isEnabled()


def test_bracket_keys_resize_the_brush(driver):
    window = driver.window
    driver.enable_mask()
    window.brush_button.click()
    before = window.brush_size_control.value()
    driver.key(Qt.Key.Key_BracketRight)
    enlarged = round(before * 1.25)
    assert window.brush_size_control.value() == enlarged
    driver.key(Qt.Key.Key_BracketLeft)
    assert window.brush_size_control.value() == round(enlarged / 1.25)


@BOTH_PREVIEW_SCALES
def test_lasso_adds_and_erases(driver):
    window = driver.window
    driver.enable_mask()
    window.lasso_button.click()
    window.add_button.click()
    driver.drag(SQUARE)
    assert len(window.mask_strokes) == 1 and window.mask_strokes[0].kind == "lasso"

    window.erase_button.click()
    driver.drag([(150, 150), (250, 150), (250, 250), (150, 250), (150, 152)])
    assert window.mask_strokes[-1].erase
    assert window.preview_mask[200, 200] == 0.0 and window.preview_mask[100, 100] == 1.0

    # Option/Alt inverts the selected paint mode.
    driver.drag(
        [(300, 200), (350, 200), (350, 260), (300, 260), (300, 202)],
        Qt.KeyboardModifier.AltModifier,
    )
    assert not window.mask_strokes[-1].erase and window.preview_mask[230, 320] == 1.0


def test_clear_can_be_undone(driver):
    window = driver.window
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(SQUARE)
    strokes = window.mask_strokes
    window.clear_mask_button.click()
    assert window.mask_strokes == () and window.preview_mask is None
    window.undo_mask_button.click()
    assert window.mask_strokes == strokes


def test_include_mode_adds_spikes_only_in_painted_areas(driver):
    window = driver.window
    window.min_diameter_control.setValue(15)
    driver.enable_mask()
    driver.select_combo_data(window.mask_mode_combo, "include")
    assert not window.show_mask_checkbox.isChecked()
    assert window.preview_mask is not None and window.preview_mask.min() == 1.0
    assert np.array_equal(driver.refresh_preview(), window.preview_base)

    window.lasso_button.click()
    driver.drag(SQUARE)
    assert window.preview_mask[100, 100] == 0.0 and window.preview_mask[500, 600] == 1.0


# ----- viewer ---------------------------------------------------------------------------


@pytest.mark.parametrize("second_press", [False, True], ids=["standard", "extra-press"])
@pytest.mark.parametrize("tool", ["pan", "brush", "lasso"])
def test_double_click_fits_without_editing_the_mask(driver, tool, second_press):
    driver.enable_mask()
    getattr(driver.window, f"{tool}_button").click()
    driver.zoom_in()
    state = driver.mask_state()
    driver.double_click(driver.near_center(), second_press)
    assert driver.is_fitted()
    assert driver.mask_state() == state


def test_an_earlier_brush_dot_survives_a_double_click(driver):
    window = driver.window
    driver.enable_mask()
    window.brush_button.click()
    driver.zoom_in()
    count = len(window.mask_strokes)
    driver.click(driver.near_center(-60, -40))
    assert len(window.mask_strokes) == count + 1
    assert len(window.mask_strokes[-1].points) == 1
    dotted = driver.mask_state()

    driver.double_click(driver.near_center(80, 50))
    assert driver.is_fitted() and driver.mask_state() == dotted

    window.pan_button.click()
    driver.zoom_in()
    driver.double_click(driver.near_center(30, 30))
    assert driver.is_fitted() and driver.mask_state() == dotted


# ----- Space shows the original -----------------------------------------------------------


def test_holding_space_shows_the_original(driver):
    window = driver.window
    driver.activate()
    driver.wait_for_processed_view()
    processed = window._processed_image
    jobs = window._preview_job_id
    checkbox = window.highlight_checkbox
    checkbox.setFocus()
    driver.process_events()
    checked = checkbox.isChecked()

    driver.space(checkbox, QEvent.Type.KeyPress)
    assert driver.shows(window._original_image)
    assert window.show_original_button.isChecked()
    driver.space(checkbox, QEvent.Type.KeyPress, autorepeat=True)
    driver.space(checkbox, QEvent.Type.KeyRelease, autorepeat=True)
    assert driver.shows(window._original_image)

    driver.space(checkbox, QEvent.Type.KeyRelease)
    assert driver.shows(processed) and not window.show_original_button.isChecked()
    assert checkbox.isChecked() == checked  # Space never toggles the focused control
    assert window._preview_job_id == jobs  # switching views renders nothing


def test_space_never_types_into_a_value_box(driver):
    window = driver.window
    driver.activate()
    driver.wait_for_processed_view()
    editor = window.strength_control.spin.lineEdit()
    editor.setFocus()
    driver.process_events()
    text = editor.text()
    driver.space(editor, QEvent.Type.KeyPress)
    driver.space(editor, QEvent.Type.KeyRelease)
    assert editor.text() == text
    assert driver.shows(window._processed_image)


def test_losing_focus_while_space_is_held_restores_the_view(driver):
    window = driver.window
    driver.activate()
    driver.wait_for_processed_view()
    processed = window._processed_image
    checkbox = window.highlight_checkbox
    driver.space(checkbox, QEvent.Type.KeyPress)
    driver.app.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
    driver.process_events()
    assert driver.shows(processed) and not window.show_original_button.isChecked()
    driver.space(checkbox, QEvent.Type.KeyRelease)
    assert driver.shows(processed)


def test_space_leaves_a_latched_original_view_in_place(driver):
    window = driver.window
    driver.activate()
    driver.wait_for_processed_view()
    window.show_original_button.setChecked(True)
    driver.process_events()
    checkbox = window.highlight_checkbox
    driver.space(checkbox, QEvent.Type.KeyPress)
    driver.space(checkbox, QEvent.Type.KeyRelease)
    assert driver.shows(window._original_image)
    assert window.show_original_button.isChecked()


def test_spikes_keep_rendering_while_the_original_is_shown(driver):
    window = driver.window
    driver.wait_for_processed_view()
    processed = window._processed_image
    window.show_original_button.setChecked(True)
    driver.process_events()
    driver.refresh_preview()
    window.strength_control.setValue(window.strength_control.value() + 0.05)
    driver.refresh_preview()
    assert driver.shows(window._original_image)
    window.show_original_button.setChecked(False)
    driver.process_events()
    assert window._processed_image is not processed
    assert driver.shows(window._processed_image)


# ----- push -------------------------------------------------------------------------------


def push(driver) -> np.ndarray:
    """Push to the fake Siril and return the pushed image, top-down."""
    driver.siril.pushed = None
    driver.window.push_to_siril()
    assert driver.wait_until(lambda: driver.siril.pushed is not None, timeout=120)
    return np.flipud(driver.siril.pushed)


@BOTH_PREVIEW_SCALES
def test_push_returns_masked_pixels_bit_identical(driver):
    window, scene = driver.window, driver.scene
    height, width = scene.shape[:2]
    window.min_diameter_control.setValue(15)
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(left_half_outline(driver))
    blocked = window.blocked_mask((height, width), 1.0)
    assert blocked[:, : width // 2 - 5].min() == 1.0
    assert blocked[:, width // 2 + 5 :].max() == 0.0

    pushed = push(driver)
    assert pushed.dtype == scene.dtype and pushed.shape == scene.shape
    blocked = blocked.astype(bool)
    assert np.array_equal(pushed[blocked], scene[blocked])
    changed = np.abs(pushed - scene).max(axis=2) > 1e-6
    assert changed[:, width // 2 + 5 :].sum() > 1000
    assert driver.siril.undo_labels == ["Star spikes"]
    assert [kind for kind, _text in driver.messages] == ["information"]


def test_push_with_the_mask_off_adds_spikes_everywhere(driver):
    window, scene = driver.window, driver.scene
    width = scene.shape[1]
    window.min_diameter_control.setValue(15)
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(left_half_outline(driver))
    window.mask_enabled_checkbox.setChecked(False)
    driver.process_events()

    changed = np.abs(push(driver) - scene).max(axis=2) > 1e-6
    assert changed[:, : width // 2 - 5].sum() > 1000
    assert changed[:, width // 2 + 5 :].sum() > 1000
