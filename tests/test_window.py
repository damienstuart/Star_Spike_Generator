"""End-to-end tests of the Telescope Spikes window, driven offscreen."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QHelpEvent, QMouseEvent
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFormLayout,
    QSlider,
    QToolTip,
    QWidget,
)

from support import LARGE_SCENE, SMALL_SCENE, line, qimage_rgb, tsp

# Run a test with the preview at full size and at 3/4 size.
BOTH_PREVIEW_SCALES = pytest.mark.parametrize(
    "driver",
    [SMALL_SCENE, LARGE_SCENE],
    indirect=True,
    ids=["preview-full-size", "preview-reduced"],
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


def test_pattern_list_offers_every_pattern(driver):
    combo = driver.window.spike_pattern_combo
    assert [combo.itemData(i) for i in range(combo.count())] == [
        "4", "6", "8", "jwst", "roman"
    ]
    assert combo.currentData() == "4"


def test_secondary_length_is_available_for_patterns_with_secondary_spikes(driver):
    window = driver.window
    for pattern, available in (
        ("4", False), ("6", True), ("8", True), ("jwst", True), ("roman", False), ("4", False)
    ):
        driver.select_combo_data(window.spike_pattern_combo, pattern)
        assert window.alternate_length_control.isEnabled() == available
        assert window.alternate_length_label.isEnabled() == available


def test_fringe_spacing_is_available_only_with_fringes(driver):
    window = driver.window
    assert window.fringes_control.value() == 0.0
    assert not window.fringe_spacing_control.isEnabled()
    assert not window.fringe_spacing_label.isEnabled()
    window.fringes_control.setValue(40.0)
    driver.process_events()
    assert window.fringe_spacing_control.isEnabled()
    assert window.fringe_spacing_label.isEnabled()
    window.fringes_control.setValue(0.0)
    driver.process_events()
    assert not window.fringe_spacing_control.isEnabled()


def test_spike_parameters_carry_the_pattern_and_fringes(driver):
    window = driver.window
    driver.select_combo_data(window.spike_pattern_combo, "jwst")
    window.alternate_length_control.setValue(35.0)
    window.fringes_control.setValue(80.0)
    window.fringe_spacing_control.setValue(12.5)
    window.angle_control.setValue(150.0)
    driver.process_events()
    parameters = window.spike_parameters()
    assert parameters["pattern"] == "jwst"
    assert parameters["secondary_length_ratio"] == pytest.approx(0.35)
    assert parameters["fringes"] == pytest.approx(0.8)
    assert parameters["fringe_spacing"] == 12.5
    assert parameters["angle"] == 150.0


def test_every_control_has_a_tooltip(driver):
    window = driver.window
    # Close and Send to Siril explain themselves.
    plain_buttons = (window.close_button, window.push_button)
    controls = window.findChildren((QAbstractButton, QComboBox, QAbstractSpinBox, QSlider))
    missing = [
        f"{type(control).__name__} {getattr(control, 'text', lambda: '')()!r}"
        for control in controls
        if control not in plain_buttons and not control.toolTip().strip()
    ]
    assert not missing
    assert all(not button.toolTip() for button in plain_buttons)


def test_wrap_tooltip_keeps_line_breaks():
    text = (
        "First paragraph, long enough that it has to wrap onto a second line "
        "at sixty characters.\n\nList:\n- one\n- two"
    )
    wrapped = tsp.wrap_tooltip(text)
    lines = wrapped.split("\n")
    assert all(len(line) <= tsp.TOOLTIP_WRAP_CHARACTERS for line in lines)
    assert lines[-4:] == ["", "List:", "- one", "- two"]
    assert " ".join(wrapped.split()) == " ".join(text.split())


def test_every_tooltip_wraps_within_the_line_length(driver):
    long_lines = []
    for widget in driver.window.findChildren(QWidget):
        for tooltip_line in tsp.wrap_tooltip(widget.toolTip()).split("\n"):
            if len(tooltip_line) > tsp.TOOLTIP_WRAP_CHARACTERS:
                long_lines.append(tooltip_line)
    assert not long_lines


def show_tooltip(driver, widget) -> str:
    """Hover ``widget`` and return the text of the tooltip shown."""
    # Qt keeps a hidden tooltip on screen briefly; wait for the last one.
    QToolTip.hideText()
    assert driver.wait_until(lambda: not QToolTip.isVisible())
    position = QPoint(widget.width() // 2, widget.height() // 2)
    event = QHelpEvent(QEvent.Type.ToolTip, position, widget.mapToGlobal(position))
    QApplication.sendEvent(widget, event)
    driver.process_events()
    return QToolTip.text() if QToolTip.isVisible() else ""


def test_tooltips_are_shown_wrapped(driver):
    window = driver.window
    for widget in (
        window.length_control.slider,
        window.fringes_control.spin,
        window.spike_pattern_combo,
        window.copy_solution_button,
    ):
        assert show_tooltip(driver, widget) == tsp.wrap_tooltip(widget.toolTip())
    assert show_tooltip(driver, window.push_button) == ""


def test_slider_reset_values_stay_with_their_units():
    control = tsp.NumericControl(0.0, 600.0, 1.0, 400.0, 0, " px")
    control.setToolTip("Spike length " + "in full-resolution pixels " * 3)
    wrapped = tsp.wrap_tooltip(control.slider.toolTip())
    assert "400\u00a0px." in wrapped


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
    assert "Double-click the slider to reset it to the saved value, 100\u00a0px." in tooltip
    assert tooltip.startswith(driver.window.min_diameter_control.toolTip())


def double_click_slider(driver, control) -> None:
    slider = control.slider
    position = QPointF(slider.width() / 2.0, slider.height() / 2.0)
    event = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        position,
        slider.mapToGlobal(position),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(slider, event)
    driver.process_events()


def test_double_click_resets_a_slider_to_its_default_before_any_save(driver):
    window = driver.window
    window.length_control.setValue(250.0)
    double_click_slider(driver, window.length_control)
    assert window.length_control.value() == tsp.DEFAULT_SETTINGS["length"]


def test_control_panel_fits_the_expanded_mask_section(driver):
    driver.window.mask_section.set_expanded(True)
    driver.process_events()
    panel = driver.window.mask_section.parentWidget()
    viewport = panel.parentWidget()
    assert viewport.width() >= panel.minimumSizeHint().width()


# ----- saved settings -------------------------------------------------------------------

# A value for every saved setting, each different from its default.
CHANGED_SETTINGS = {
    "star_source": "image",
    "magnitude_limit": 8.5,
    "magnitude_fade": 1.0,
    "length_follows_brightness": 75.0,
    "min_diameter": 60.0,
    "feather": 12.5,
    "highlight": True,
    "spike_pattern": "jwst",
    "angle": 130.0,
    "length": 250.0,
    "alternate_length": 45.0,
    "width": 1.5,
    "strength": 1.2,
    "fringes": 70.0,
    "fringe_spacing": 12.5,
    "preview_resolution": 1200,
    "mask_mode": "include",
    "brush_size": 80.0,
    "show_mask_overlay": True,
}


def test_changed_settings_differ_from_every_default():
    assert CHANGED_SETTINGS.keys() == tsp.DEFAULT_SETTINGS.keys()
    for key, value in CHANGED_SETTINGS.items():
        assert value != tsp.DEFAULT_SETTINGS[key], key


def test_first_window_opens_with_the_defaults(driver):
    window = driver.window
    assert window.current_settings() == tsp.DEFAULT_SETTINGS
    assert window.saved_settings == tsp.DEFAULT_SETTINGS
    assert window.alternate_length_control.value() == 60.0
    assert window.width_control.value() == 3.0
    assert window.strength_control.value() == 0.75
    assert window.preview_resolution_combo.currentData() == 2400


def test_saved_settings_open_in_the_next_window(open_window, monkeypatch):
    first = open_window(LARGE_SCENE)
    first.window.apply_settings(CHANGED_SETTINGS)
    first.window.save_settings_button.click()
    first.process_events()
    assert first.window.saved_settings == CHANGED_SETTINGS
    assert first.window.statusBar().currentMessage() == "Settings saved."
    # Changes after saving, and the mask and tool, are not saved.
    first.window.width_control.setValue(7.0)
    first.enable_mask()
    first.window.brush_button.click()
    first.process_events()
    first.window.close()

    preview_sizes = []
    resize_preview = tsp.resize_preview

    def counting_resize_preview(rgb, max_side=tsp.PREVIEW_MAX):
        preview_sizes.append(max_side)
        return resize_preview(rgb, max_side)

    monkeypatch.setattr(tsp, "resize_preview", counting_resize_preview)
    second = open_window(LARGE_SCENE)
    window = second.window
    assert window.current_settings() == CHANGED_SETTINGS
    assert window.saved_settings == CHANGED_SETTINGS
    # The first preview is built once, at the saved resolution.
    assert preview_sizes == [1200]
    assert max(window.preview_base.shape[:2]) == 1200
    assert window.viewer.source_image.width() == window.preview_base.shape[1]
    # Saved values reach everything that depends on them.
    assert window.alternate_length_control.isEnabled()
    assert window.fringe_spacing_control.isEnabled()
    assert window.viewer.mask_visible and window.viewer.include_mode
    assert window.viewer.brush_diameter == pytest.approx(80.0 * window.preview_scale)
    assert not window.mask_enabled_checkbox.isChecked()
    assert not window.mask_section.is_expanded()
    assert window.viewer.tool == "pan"


def test_double_click_resets_a_slider_to_its_saved_value(open_window):
    first = open_window()
    first.window.apply_settings(CHANGED_SETTINGS)
    first.window.save_settings_button.click()
    first.process_events()
    first.window.close()

    driver = open_window()
    window = driver.window
    controls = window.numeric_setting_controls()
    for key, control in controls.items():
        saved = CHANGED_SETTINGS[key]
        moved = control.spin.maximum() if saved == control.spin.minimum() else control.spin.minimum()
        control.setValue(moved)
        double_click_slider(driver, control)
        assert control.value() == saved, key
    assert "saved value, 250\u00a0px." in window.length_control.slider.toolTip()


def test_saving_changes_what_a_double_click_restores(driver):
    window = driver.window
    window.length_control.setValue(320.0)
    window.save_settings_button.click()
    driver.process_events()
    assert "saved value, 320\u00a0px." in window.length_control.slider.toolTip()
    window.length_control.setValue(500.0)
    double_click_slider(driver, window.length_control)
    assert window.length_control.value() == 320.0
    # Reset to defaults changes the controls, not the saved values.
    window.reset_button.click()
    driver.process_events()
    window.length_control.setValue(500.0)
    double_click_slider(driver, window.length_control)
    assert window.length_control.value() == 320.0


def test_saved_values_outside_a_slider_range_reset_to_its_limit(settings_folder, open_window):
    path = settings_folder / "TelescopeSpikes" / "settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text("[General]\nlength=5000\n")
    driver = open_window()
    window = driver.window
    window.length_control.setValue(100.0)
    double_click_slider(driver, window.length_control)
    assert window.length_control.value() == 600.0
    assert "saved value, 600\u00a0px." in window.length_control.slider.toolTip()


def test_every_saved_slider_setting_has_a_reset_value(driver):
    window = driver.window
    sliders = {
        key
        for key, default in tsp.DEFAULT_SETTINGS.items()
        if isinstance(default, float)
    }
    assert set(window.numeric_setting_controls()) == sliders
    assert all(
        isinstance(control, tsp.NumericControl)
        for control in window.numeric_setting_controls().values()
    )


def test_closing_without_saving_saves_nothing(open_window, settings_folder):
    first = open_window()
    first.window.apply_settings(CHANGED_SETTINGS)
    first.process_events()
    first.window.close()
    assert not (settings_folder / "TelescopeSpikes" / "settings.ini").exists()
    assert open_window().window.current_settings() == tsp.DEFAULT_SETTINGS


def test_settings_file_location(settings_folder):
    store = tsp.settings_store()
    expected = settings_folder / "TelescopeSpikes" / "settings.ini"
    assert store.fileName() == str(expected)


def write_previous_settings(settings_folder, text: str):
    path = settings_folder / "StarSpikeGenerator" / "settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


def test_settings_saved_under_the_previous_name_are_copied(settings_folder, open_window):
    previous = write_previous_settings(
        settings_folder, "[General]\nlength=250\nspike_count=8\nwidth=1.5\n"
    )
    before = previous.read_text()
    window = open_window().window
    assert window.length_control.value() == 250.0
    assert window.width_control.value() == 1.5
    assert window.spike_pattern() == "8"
    assert (settings_folder / "TelescopeSpikes" / "settings.ini").exists()
    assert previous.read_text() == before  # the old file is left as it was


def test_existing_settings_win_over_the_previous_name(settings_folder):
    write_previous_settings(settings_folder, "[General]\nlength=250\n")
    current = settings_folder / "TelescopeSpikes" / "settings.ini"
    current.parent.mkdir(parents=True)
    current.write_text("[General]\nlength=320\n")
    assert tsp.load_settings(tsp.settings_store())["length"] == 320.0


def test_without_any_saved_settings_nothing_is_written(settings_folder):
    tsp.settings_store()
    assert not (settings_folder / "TelescopeSpikes").exists()


def test_unusable_saved_values_use_the_defaults(settings_folder, open_window):
    path = settings_folder / "TelescopeSpikes" / "settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text(
        "[General]\n"
        "width=wide\n"
        "angle=nan\n"
        "spike_pattern=hexagon\n"
        "fringes=lots\n"
        "preview_resolution=1000\n"
        "mask_mode=sideways\n"
        "highlight=true\n"
        "strength=1.25\n"
        "length=5000\n"
    )
    expected = dict(
        tsp.DEFAULT_SETTINGS, highlight=True, strength=1.25, length=5000.0
    )
    assert tsp.load_settings(tsp.settings_store()) == expected
    # Values outside a control's range are clamped by the control.
    window = open_window().window
    assert window.length_control.value() == 600.0
    assert window.current_settings() == dict(expected, length=600.0)


@pytest.mark.parametrize("count", ["4", "6", "8"])
def test_settings_with_a_spike_count_open_with_that_pattern(settings_folder, count):
    path = settings_folder / "TelescopeSpikes" / "settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text(f"[General]\nspike_count={count}\nalternate_length=45\n")
    settings = tsp.load_settings(tsp.settings_store())
    assert settings["spike_pattern"] == count
    assert settings["alternate_length"] == 45.0


def test_a_saved_pattern_wins_over_an_old_spike_count(settings_folder):
    path = settings_folder / "TelescopeSpikes" / "settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text("[General]\nspike_count=8\nspike_pattern=roman\n")
    assert tsp.load_settings(tsp.settings_store())["spike_pattern"] == "roman"


def test_an_unknown_old_spike_count_uses_the_default_pattern(settings_folder):
    path = settings_folder / "TelescopeSpikes" / "settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text("[General]\nspike_count=5\n")
    assert tsp.load_settings(tsp.settings_store())["spike_pattern"] == "4"


def test_reset_to_defaults_keeps_the_painted_mask(driver):
    window = driver.window
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(SQUARE)
    strokes, history = driver.mask_state()
    window.apply_settings(CHANGED_SETTINGS)
    window.show_original_button.setChecked(True)
    window.reset_button.click()
    driver.process_events()
    assert window.current_settings() == tsp.DEFAULT_SETTINGS
    assert not window.mask_enabled_checkbox.isChecked()
    assert not window.mask_section.is_expanded()
    assert window.viewer.tool == "pan"
    assert not window.show_original_button.isChecked()
    assert driver.mask_state() == (strokes, history)


def test_reset_to_saved_restores_the_last_saved_settings(open_window):
    tsp.save_settings(tsp.settings_store(), CHANGED_SETTINGS)
    driver = open_window()
    window = driver.window
    driver.enable_mask()
    window.lasso_button.click()
    driver.drag(SQUARE)
    strokes, history = driver.mask_state()
    window.reset_button.click()
    driver.process_events()
    assert window.current_settings() == tsp.DEFAULT_SETTINGS
    window.reset_saved_button.click()
    driver.process_events()
    assert window.current_settings() == CHANGED_SETTINGS
    assert not window.mask_enabled_checkbox.isChecked()
    assert driver.mask_state() == (strokes, history)

    # Saving during the session moves what Reset to saved restores.
    window.width_control.setValue(4.5)
    window.save_settings_button.click()
    window.width_control.setValue(8.0)
    window.reset_saved_button.click()
    driver.process_events()
    assert window.current_settings() == dict(CHANGED_SETTINGS, width=4.5)
    assert tsp.load_settings(tsp.settings_store()) == window.current_settings()


def test_save_failure_is_reported(driver, monkeypatch):
    window = driver.window
    monkeypatch.setattr(tsp, "save_settings", lambda store, settings: False)
    window.width_control.setValue(7.0)
    window.save_settings_button.click()
    driver.process_events()
    assert window.saved_settings == tsp.DEFAULT_SETTINGS
    assert window.statusBar().currentMessage().startswith("Could not save the settings")
    assert any("Could not save the settings" in entry for entry in driver.siril.logs)


def contrast_ratio(first, second) -> float:
    """WCAG contrast ratio between two QColors."""

    def luminance(color) -> float:
        channels = []
        for value in (color.redF(), color.greenF(), color.blueF()):
            channels.append(
                value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            )
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    light, dark = sorted((luminance(first), luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize(
    "window_rgb, text_rgba",
    [((236, 236, 236), (0, 0, 0, 216)), ((50, 50, 50), (255, 255, 255, 216))],
    ids=["light", "dark"],
)
def test_shortcut_hint_is_readable_in_light_and_dark_themes(
    driver, qapp, window_rgb, text_rgba
):
    from PyQt6.QtGui import QColor, QPalette

    original = qapp.palette()
    themed = QPalette(original)
    themed.setColor(QPalette.ColorRole.Window, QColor(*window_rgb))
    themed.setColor(QPalette.ColorRole.WindowText, QColor(*text_rgba))
    try:
        qapp.setPalette(themed)
        driver.process_events()
        hint = driver.window.shortcut_hint.palette().color(QPalette.ColorRole.WindowText)
        background = QColor(*window_rgb)
        text = tsp.secondary_text_color(themed)
        assert hint == text
        ratio = contrast_ratio(hint, background)
        # Readable, yet dimmer than the main text.
        assert ratio >= 4.5
        full_text = QColor(*text_rgba[:3])
        assert ratio < contrast_ratio(full_text, background)
    finally:
        qapp.setPalette(original)
        driver.process_events()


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


def view_state(driver) -> tuple[float, tuple[float, float]]:
    """
    Screen pixels per full-resolution pixel, and the full-resolution point
    at the center of the viewport.
    """
    viewer = driver.viewer
    scale = driver.window.displayed_scale()
    viewport = viewer.viewport()
    center = viewer.image_point(
        QPointF(viewport.width() / 2.0, viewport.height() / 2.0)
    )
    return viewer.zoom * scale, (center.x() / scale, center.y() / scale)


def wait_for_preview_resolution(driver) -> None:
    window = driver.window
    assert driver.wait_until(
        lambda: driver.viewer.source_image.width() == window.preview_base.shape[1]
    ), "the new preview never appeared"


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
@pytest.mark.parametrize("show_original", [False, True], ids=["processed", "original"])
@pytest.mark.parametrize("resolution", [1200, 0], ids=["lower", "full"])
def test_changing_preview_resolution_keeps_the_zoomed_view(
    driver, resolution, show_original
):
    window, viewer = driver.window, driver.viewer
    driver.zoom_in(2.0)
    # Near the image's corner: the view is kept even at the edges.
    driver.center_on(0.08, 0.93)
    window.show_original_button.setChecked(show_original)
    driver.process_events()
    magnification, center = view_state(driver)

    driver.select_combo_data(window.preview_resolution_combo, resolution)
    wait_for_preview_resolution(driver)
    if not show_original:
        driver.wait_for_processed_view()
    new_magnification, new_center = view_state(driver)
    assert not viewer.fit_mode
    assert new_magnification == pytest.approx(magnification, rel=1e-9)
    assert new_center == pytest.approx(center, abs=1e-6)
    assert viewer.brush_diameter == pytest.approx(
        window.brush_size_control.value() * window.preview_scale
    )


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_magnification_beyond_the_zoom_limit_is_capped(driver):
    window, viewer = driver.window, driver.viewer
    driver.select_combo_data(window.preview_resolution_combo, 0)
    wait_for_preview_resolution(driver)
    driver.zoom_in(viewer.MAX_ZOOM)
    driver.center_on(0.02, 0.97)
    _magnification, center = view_state(driver)
    driver.select_combo_data(window.preview_resolution_combo, 1200)
    wait_for_preview_resolution(driver)
    assert viewer.zoom == viewer.MAX_ZOOM
    _magnification, new_center = view_state(driver)
    assert new_center == pytest.approx(center, abs=1e-6)


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_changing_preview_resolution_when_fitted_fits_the_new_preview(driver):
    assert driver.is_fitted()
    driver.select_combo_data(driver.window.preview_resolution_combo, 1200)
    wait_for_preview_resolution(driver)
    assert driver.is_fitted()


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_strokes_land_where_drawn_while_a_new_preview_renders(driver):
    window, viewer = driver.window, driver.viewer
    driver.enable_mask()
    window.lasso_button.click()
    shown_scale = window.displayed_scale()
    driver.select_combo_data(window.preview_resolution_combo, 1200)
    # Hold the new preview back, so the stroke is drawn on the old image.
    window.timer.stop()
    assert window.preview_scale != shown_scale
    driver.drag(SQUARE)
    # Half a screen pixel, plus room for floating-point rounding when a point
    # lands exactly on the half-pixel boundary.
    tolerance = 0.5 / (viewer.zoom * shown_scale) + 1e-9
    for (x, y), (stroke_x, stroke_y) in zip(SQUARE, window.mask_strokes[-1].points):
        assert abs(stroke_x - x / shown_scale) <= tolerance
        assert abs(stroke_y - y / shown_scale) <= tolerance


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_a_stroke_in_progress_continues_on_the_new_preview(driver):
    from PyQt6.QtTest import QTest

    window, viewer = driver.window, driver.viewer
    driver.enable_mask()
    window.brush_button.click()
    viewport = viewer.viewport()
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    old_scale = window.displayed_scale()
    old_zoom = viewer.zoom
    start, middle = (200.0, 200.0), (600.0, 300.0)  # old preview pixels
    driver.select_combo_data(window.preview_resolution_combo, 1200)
    window.timer.stop()
    QTest.mousePress(viewport, left, none, driver.viewport_pos(*start))
    QTest.mouseMove(viewport, driver.viewport_pos(*middle))
    driver.process_events()
    window.request_preview()
    wait_for_preview_resolution(driver)
    new_scale = window.displayed_scale()
    end = (500.0, 450.0)  # new preview pixels
    QTest.mouseMove(viewport, driver.viewport_pos(*end))
    driver.process_events()
    QTest.mouseRelease(viewport, left, none, driver.viewport_pos(*end))
    driver.process_events()

    stroke = window.mask_strokes[-1]
    expected = [
        (start[0] / old_scale, start[1] / old_scale),
        (middle[0] / old_scale, middle[1] / old_scale),
        (end[0] / new_scale, end[1] / new_scale),
    ]
    # Half a screen pixel, plus room for floating-point rounding when a point
    # lands exactly on the half-pixel boundary.
    tolerance = 0.5 / min(old_zoom * old_scale, viewer.zoom * new_scale) + 1e-9
    assert len(stroke.points) == 3
    for (x, y), (stroke_x, stroke_y) in zip(expected, stroke.points):
        assert abs(stroke_x - x) <= tolerance
        assert abs(stroke_y - y) <= tolerance
    assert stroke.diameter == window.brush_size_control.value()


# ----- viewer: wheel zoom -------------------------------------------------------------------


def send_wheel(driver, pos: QPointF, steps: float) -> None:
    from PyQt6.QtCore import QPoint
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtWidgets import QApplication

    viewport = driver.viewer.viewport()
    event = QWheelEvent(
        QPointF(pos),
        QPointF(viewport.mapToGlobal(QPointF(pos))),
        QPoint(),
        QPoint(0, int(round(120 * steps))),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, event)
    driver.process_events()


def test_viewer_has_no_scroll_bars(driver):
    from PyQt6.QtWidgets import QScrollBar

    assert not driver.viewer.findChildren(QScrollBar)


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
@pytest.mark.parametrize(
    "fraction", [(0.5, 0.5), (0.04, 0.08), (0.97, 0.9)], ids=["middle", "corner", "edge"]
)
def test_wheel_zoom_keeps_the_point_under_the_pointer(driver, fraction):
    viewer = driver.viewer
    image = viewer.source_image
    # From the fitted view, where the image is smaller than the view on one
    # axis, through zooming in and out.
    assert driver.is_fitted()
    target = QPointF(fraction[0] * image.width(), fraction[1] * image.height())
    pointer = viewer.view_point(target)
    zooms = []
    for steps in (1, 3, 2, -4, 5, -1.5, -6):
        send_wheel(driver, pointer, steps)
        zooms.append(viewer.zoom)
        under = viewer.image_point(pointer)
        assert (under.x(), under.y()) == pytest.approx((target.x(), target.y()), abs=1e-6)
    assert len(set(zooms)) == len(zooms)


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_wheel_zoom_over_the_background_keeps_the_nearest_image_point(driver):
    viewer = driver.viewer
    image = viewer.source_image
    view = viewer.viewport()
    offset = viewer.offset
    # The fitted image leaves a band of background on one axis.
    if offset.y() > 2:
        pointer = QPointF(view.width() * 0.3, offset.y() / 2.0)
    else:
        pointer = QPointF(offset.x() / 2.0, view.height() * 0.3)
    nearest = viewer.source_point(pointer)
    nearest_view = viewer.view_point(nearest)
    assert nearest_view != pointer
    for steps in (4, 4, 3):
        send_wheel(driver, pointer, steps)
        moved = viewer.view_point(nearest)
        assert (moved.x(), moved.y()) == pytest.approx(
            (nearest_view.x(), nearest_view.y()), abs=1e-6
        )
    # The image still fills part of the view.
    corner = viewer.view_point(QPointF(image.width(), image.height()))
    assert viewer.offset.x() < view.width() and corner.x() > 0
    assert viewer.offset.y() < view.height() and corner.y() > 0


def brush_ring_is_drawn_at(driver, center: QPointF) -> bool:
    """Whether the brush outline's colored ring is drawn around ``center``."""
    viewer = driver.viewer
    image = viewer.viewport().grab().toImage()
    ratio = image.width() / viewer.viewport().width()
    radius = viewer.brush_diameter * viewer.zoom / 2.0
    found = 0
    for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        x = center.x() + radius * np.cos(angle)
        y = center.y() + radius * np.sin(angle)
        best = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                px = int(round((x + dx) * ratio))
                py = int(round((y + dy) * ratio))
                if 0 <= px < image.width() and 0 <= py < image.height():
                    color = image.pixelColor(px, py)
                    best = max(best, color.blue() - color.red())
        found += best > 60
    return found >= 12


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_brush_outline_stays_under_the_pointer_while_zooming(driver):
    viewer = driver.viewer
    select_tool(driver, "brush")
    pointer = QPointF(driver.near_center(120, -80))
    send_mouse(driver, MOVE, pointer.toPoint())
    assert brush_ring_is_drawn_at(driver, pointer)
    for steps in (3, 2, -1):
        send_wheel(driver, pointer, steps)
        assert viewer._hover == pointer
        assert brush_ring_is_drawn_at(driver, pointer)
        assert not brush_ring_is_drawn_at(driver, pointer + QPointF(40, 25))


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_resizing_the_window_keeps_the_middle_of_the_view(driver):
    window, viewer = driver.window, driver.viewer
    driver.zoom_in(2.0)
    driver.center_on(0.3, 0.7)
    view = viewer.viewport()
    middle = viewer.image_point(QPointF(view.width() / 2.0, view.height() / 2.0))
    window.resize(1250, 820)
    driver.process_events()
    assert view.width() != 0
    new_middle = viewer.image_point(QPointF(view.width() / 2.0, view.height() / 2.0))
    assert (new_middle.x(), new_middle.y()) == pytest.approx((middle.x(), middle.y()), abs=1e-6)


# ----- viewer: panning ------------------------------------------------------------------

LEFT, MIDDLE = Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton
NO_KEY, PAN_KEY = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier
CROSS = Qt.CursorShape.CrossCursor
OPEN_HAND = Qt.CursorShape.OpenHandCursor
CLOSED_HAND = Qt.CursorShape.ClosedHandCursor
PRESS, MOVE, RELEASE = (
    QEvent.Type.MouseButtonPress,
    QEvent.Type.MouseMove,
    QEvent.Type.MouseButtonRelease,
)

# These tests deliver mouse and key events straight to the widgets. QTest
# would also update Qt's global keyboard-modifier state, so a pan key held in
# one test would carry into later QTest mouse moves.


def send_mouse(driver, event_type, pos, button=Qt.MouseButton.NoButton, modifiers=NO_KEY):
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication

    viewport = driver.viewer.viewport()
    held = button if event_type == PRESS else Qt.MouseButton.NoButton
    event = QMouseEvent(
        event_type,
        QPointF(pos),
        QPointF(viewport.mapToGlobal(pos)),
        button,
        held,
        modifiers,
    )
    QApplication.sendEvent(viewport, event)
    driver.process_events()


def send_pan_key(driver, widget, event_type) -> None:
    from PyQt6.QtGui import QKeyEvent
    from PyQt6.QtWidgets import QApplication

    modifiers = PAN_KEY if event_type == QEvent.Type.KeyPress else NO_KEY
    QApplication.sendEvent(widget, QKeyEvent(event_type, Qt.Key.Key_Control, modifiers))
    driver.process_events()


def cursor_shape(driver):
    return driver.viewer.viewport().cursor().shape()


def select_tool(driver, tool: str) -> None:
    driver.enable_mask()
    buttons = {
        "pan": driver.window.pan_button,
        "lasso": driver.window.lasso_button,
        "brush": driver.window.brush_button,
    }
    buttons[tool].click()
    driver.process_events()


@pytest.mark.parametrize(
    "tool, button, modifier, cursor_after",
    [
        ("pan", LEFT, NO_KEY, OPEN_HAND),
        ("lasso", MIDDLE, NO_KEY, CROSS),
        ("brush", MIDDLE, NO_KEY, CROSS),
        ("lasso", LEFT, PAN_KEY, OPEN_HAND),
        ("brush", LEFT, PAN_KEY, OPEN_HAND),
    ],
    ids=["pan-tool", "lasso-middle", "brush-middle", "lasso-pan-key", "brush-pan-key"],
)
def test_drag_pans_without_painting(driver, tool, button, modifier, cursor_after):
    viewer = driver.viewer
    select_tool(driver, tool)
    driver.zoom_in(3.0)
    before = driver.mask_state()
    start = QPointF(viewer.offset)
    send_mouse(driver, PRESS, driver.near_center(), button, modifier)
    assert cursor_shape(driver) == CLOSED_HAND
    assert viewer._hover is None
    for step in (1, 2, 3):
        send_mouse(driver, MOVE, driver.near_center(-20 * step, -15 * step), modifiers=modifier)
    send_mouse(driver, RELEASE, driver.near_center(-60, -45), button, modifier)
    # The image follows the pointer.
    assert viewer.offset == start + QPointF(-60, -45)
    assert driver.mask_state() == before
    assert cursor_shape(driver) == cursor_after


@pytest.mark.parametrize("tool", ["lasso", "brush"])
def test_pan_key_shows_the_pan_hand_over_the_lasso_and_brush(driver, tool):
    window, viewer = driver.window, driver.viewer
    driver.activate()
    select_tool(driver, tool)
    send_mouse(driver, MOVE, driver.near_center())
    assert cursor_shape(driver) == CROSS
    assert (viewer._hover is not None) == (tool == "brush")

    send_pan_key(driver, window, QEvent.Type.KeyPress)
    assert cursor_shape(driver) == OPEN_HAND
    assert viewer._hover is None  # the brush outline is hidden

    send_pan_key(driver, window, QEvent.Type.KeyRelease)
    assert cursor_shape(driver) == CROSS
    assert (viewer._hover is not None) == (tool == "brush")


def test_pan_key_reaches_the_viewer_from_any_focused_control(driver):
    window = driver.window
    driver.activate()
    select_tool(driver, "brush")
    spin = window.width_control.spin
    spin.setFocus()
    driver.process_events()
    send_pan_key(driver, spin, QEvent.Type.KeyPress)
    assert cursor_shape(driver) == OPEN_HAND
    send_pan_key(driver, spin, QEvent.Type.KeyRelease)
    assert cursor_shape(driver) == CROSS


def test_pan_key_released_in_another_window_is_noticed(driver):
    from PyQt6.QtWidgets import QApplication

    window = driver.window
    driver.activate()
    select_tool(driver, "lasso")
    send_pan_key(driver, window, QEvent.Type.KeyPress)
    assert cursor_shape(driver) == OPEN_HAND
    # Cmd+Tab: the window loses focus before the key is released.
    QApplication.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
    driver.process_events()
    assert cursor_shape(driver) == CROSS
    # Pressed while another window had focus: the next mouse move notices.
    send_mouse(driver, MOVE, driver.near_center(), modifiers=PAN_KEY)
    assert cursor_shape(driver) == OPEN_HAND
    send_mouse(driver, MOVE, driver.near_center(5, 5))
    assert cursor_shape(driver) == CROSS


def test_pan_key_pressed_during_a_stroke_lets_it_finish(driver):
    window, viewer = driver.window, driver.viewer
    driver.activate()
    select_tool(driver, "brush")
    points = [(100.0, 100.0), (300.0, 150.0), (500.0, 250.0)]
    send_mouse(driver, PRESS, driver.viewport_pos(*points[0]), LEFT)
    send_mouse(driver, MOVE, driver.viewport_pos(*points[1]))
    send_pan_key(driver, window, QEvent.Type.KeyPress)
    # The stroke keeps painting with its crosshair and brush outline.
    assert cursor_shape(driver) == CROSS
    assert viewer._hover is not None
    send_mouse(driver, MOVE, driver.viewport_pos(*points[2]), modifiers=PAN_KEY)
    send_mouse(driver, RELEASE, driver.viewport_pos(*points[2]), LEFT, PAN_KEY)
    assert len(window.mask_strokes) == 1
    assert len(window.mask_strokes[0].points) == 3
    # With the key still held, the next drag pans.
    assert cursor_shape(driver) == OPEN_HAND
    assert viewer._hover is None
    send_pan_key(driver, window, QEvent.Type.KeyRelease)
    assert cursor_shape(driver) == CROSS
    assert viewer._hover is not None


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_panning_stops_when_the_image_edge_reaches_the_middle(driver):
    viewer = driver.viewer
    driver.zoom_in(2.0)
    view = viewer.viewport()
    start = driver.near_center()
    send_mouse(driver, PRESS, start, LEFT)
    for step in range(1, 11):
        send_mouse(driver, MOVE, start + QPoint(800 * step, 0))
    send_mouse(driver, RELEASE, start + QPoint(8000, 0), LEFT)
    # The image's left edge stops at the middle of the view.
    assert viewer.offset.x() == pytest.approx(view.width() / 2.0)
    # Dragging back moves it at once.
    send_mouse(driver, PRESS, start, LEFT)
    send_mouse(driver, MOVE, start + QPoint(-100, 0))
    send_mouse(driver, RELEASE, start + QPoint(-100, 0), LEFT)
    assert viewer.offset.x() == pytest.approx(view.width() / 2.0 - 100)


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
    assert driver.messages == [
        ("information", "The full-resolution result was sent to Siril.")
    ]
    assert window.push_button.text() == "Send to Siril"
    assert window.push_button.isEnabled()


def test_push_does_not_save_the_settings(driver, settings_folder):
    window = driver.window
    window.width_control.setValue(1.5)
    push(driver)
    assert not (settings_folder / "TelescopeSpikes" / "settings.ini").exists()
    assert window.saved_settings == tsp.DEFAULT_SETTINGS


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
