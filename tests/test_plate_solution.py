"""
Copying a plate solution from another FITS file of the same image: reading
FITS headers, building the header sent to Siril, and the window's Copy plate
solution button, which keeps a copy only once the catalog stars line up.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from support import (
    SMALL_SCENE,
    SolvedFakeSiril,
    catalog_starfield,
    fits_card,
    image_header_cards,
    plate_solution_cards,
    tsp,
    write_fits_file,
)

HEIGHT, WIDTH = SMALL_SCENE
SHAPE = (HEIGHT, WIDTH)


def unsolved_siril(tmp_path, **options) -> SolvedFakeSiril:
    image, stars = catalog_starfield(*SMALL_SCENE)
    workdir = tmp_path / "workdir"
    workdir.mkdir(exist_ok=True)
    return SolvedFakeSiril(np.flipud(image), stars, workdir, solved=False, **options)


def solved_file(
    tmp_path,
    name: str = "starless.fit",
    ra: float = 150.0,
    size: tuple[int, int] = (WIDTH, HEIGHT),
    top_down: bool = False,
    compress: bool = False,
) -> str:
    """A plate-solved FITS file of the test image, with an exposure keyword."""
    cards = image_header_cards(
        *size,
        top_down=top_down,
        extra=[fits_card("EXPTIME", 120.0), *plate_solution_cards(ra=ra)],
    )
    return write_fits_file(tmp_path / name, cards, compress=compress)


def keywords(header: str) -> list[str]:
    return [tsp.card_keyword(card) for card in header.split("\n") if card.strip()]


# ----- reading FITS headers ----------------------------------------------------


def test_card_values_are_read_without_quotes_or_comments():
    assert tsp.card_value(fits_card("OBJECT", "M 31's core", "target")) == "M 31's core"
    assert tsp.card_value(fits_card("OBJECT", "a / b")) == "a / b"
    assert tsp.card_value(fits_card("CRVAL1", 150.25, "degrees")) == "150.25"
    assert tsp.card_value(fits_card("PLTSOLVD", True)) == "T"
    assert tsp.card_value(fits_card("COMMENT")) is None
    assert tsp.card_value("HISTORY = not a value card".ljust(80)) is None


@pytest.mark.parametrize("compress", [False, True])
def test_reads_the_primary_header(tmp_path, compress):
    path = solved_file(tmp_path, "image.fit.gz" if compress else "image.fit", compress=compress)
    values = tsp.header_values(tsp.read_fits_image_header(path))
    assert tsp.header_image_size(values) == (WIDTH, HEIGHT)
    assert values["CTYPE1"] == "RA---TAN-SIP"
    assert values["CRVAL1"] == "150.0"


def test_reads_the_image_header_of_a_tile_compressed_file(tmp_path):
    primary = [
        fits_card("SIMPLE", True),
        fits_card("BITPIX", 8),
        fits_card("NAXIS", 0),
        fits_card("EXTEND", True),
    ]
    extension = [
        fits_card("XTENSION", "BINTABLE"),
        fits_card("BITPIX", 8),
        fits_card("NAXIS", 2),
        fits_card("NAXIS1", 8),
        fits_card("NAXIS2", HEIGHT),
        fits_card("ZIMAGE", True),
        fits_card("ZNAXIS", 3),
        fits_card("ZNAXIS1", WIDTH),
        fits_card("ZNAXIS2", HEIGHT),
        fits_card("ZNAXIS3", 3),
        *plate_solution_cards(),
    ]
    path = write_fits_file(tmp_path / "image.fit.fz", primary, extension)
    values = tsp.header_values(tsp.read_fits_image_header(path))
    assert tsp.header_image_size(values) == (WIDTH, HEIGHT)
    assert values["CTYPE2"] == "DEC--TAN-SIP"


def test_a_file_that_isnt_fits_is_rejected(tmp_path):
    path = tmp_path / "notes.fit"
    path.write_text("These are not the pixels you are looking for.\n")
    with pytest.raises(tsp.PlateSolutionError, match="notes.fit isn't a FITS file"):
        tsp.read_fits_image_header(str(path))


def test_a_header_without_an_end_card_is_rejected(tmp_path):
    path = tmp_path / "cut.fit"
    path.write_bytes(fits_card("SIMPLE", True).encode("ascii") * 72)
    with pytest.raises(tsp.PlateSolutionError, match="incomplete FITS header"):
        tsp.read_fits_image_header(str(path))


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(tsp.PlateSolutionError, match="gone.fit couldn't be read"):
        tsp.read_fits_image_header(str(tmp_path / "gone.fit"))


# ----- copying into the image's header ---------------------------------------------


def test_the_plate_solution_is_copied_and_other_keywords_kept(tmp_path):
    siril = unsolved_siril(tmp_path)
    # A pointing estimate the image already has is replaced.
    siril.header_cards.append(fits_card("OBJCTRA", "09 59 00.000"))
    original = siril.get_image_fits_header()

    previous = tsp.copy_plate_solution(siril, solved_file(tmp_path), SHAPE)

    assert previous == original
    assert siril.solved
    assert tsp.image_plate_solved(siril, SHAPE)
    header = siril.header_sets[-1]
    sent = keywords(header)
    assert sent[-1] == "END"
    # The image keeps its own keywords, including its exposure, not the file's.
    values = tsp.header_values(header.split("\n"))
    assert values["EXPTIME"] == "60.0"
    assert values["NAXIS1"] == str(WIDTH)
    for keyword in ("CTYPE1", "CRVAL1", "CDELT2", "PC1_1", "A_ORDER", "A_2_0", "B_0_2", "PLTSOLVD"):
        assert sent.count(keyword) == 1, keyword
    assert sent.count("OBJCTRA") == 1
    assert values["OBJCTRA"] == "10 00 00.000"


def test_sirils_header_terminator_is_not_sent_back(tmp_path):
    siril = unsolved_siril(tmp_path)
    assert siril.get_image_fits_header().endswith("\n\x00")
    tsp.copy_plate_solution(siril, solved_file(tmp_path), SHAPE)
    header = siril.header_sets[-1]
    assert "\x00" not in header
    assert all(len(card) == 80 for card in header.split("\n"))
    assert siril.solved


def test_siril_header_cards_drop_characters_fits_doesnt_allow():
    header = "SIMPLE  =                    T\nBAD\tKEY= 1\n\n\x00"
    cards = tsp.siril_header_cards(header)
    assert [card.rstrip() for card in cards] == ["SIMPLE  =                    T", "BADKEY= 1"]
    assert all(len(card) == 80 for card in cards)


def test_a_tile_compressed_file_can_be_the_source(tmp_path):
    siril = unsolved_siril(tmp_path)
    primary = [fits_card("SIMPLE", True), fits_card("BITPIX", 8), fits_card("NAXIS", 0)]
    extension = [
        fits_card("XTENSION", "BINTABLE"),
        fits_card("ZIMAGE", True),
        fits_card("ZNAXIS1", WIDTH),
        fits_card("ZNAXIS2", HEIGHT),
        *plate_solution_cards(),
    ]
    path = write_fits_file(tmp_path / "starless.fit.fz", primary, extension)
    tsp.copy_plate_solution(siril, path, SHAPE)
    assert siril.solved


@pytest.mark.parametrize("top_down", [False, True])
def test_matching_row_orders_are_accepted(tmp_path, top_down):
    siril = unsolved_siril(tmp_path)
    if top_down:
        siril.header_cards.append(fits_card("ROWORDER", "TOP-DOWN"))
    tsp.copy_plate_solution(siril, solved_file(tmp_path, top_down=top_down), SHAPE)
    assert siril.solved


@pytest.mark.parametrize(
    "make_file, message",
    [
        (
            lambda tmp_path: solved_file(tmp_path, size=(WIDTH - 10, HEIGHT)),
            f"starless.fit is {WIDTH - 10} × {HEIGHT} px, but the image is {WIDTH} × {HEIGHT} px",
        ),
        (
            lambda tmp_path: write_fits_file(
                tmp_path / "starless.fit", image_header_cards(WIDTH, HEIGHT)
            ),
            "starless.fit isn't plate-solved",
        ),
        (
            lambda tmp_path: solved_file(tmp_path, top_down=True),
            "opposite order",
        ),
        (
            lambda tmp_path: write_fits_file(
                tmp_path / "starless.fit",
                [fits_card("SIMPLE", True), fits_card("NAXIS", 0)],
                [fits_card("XTENSION", "BINTABLE"), fits_card("NAXIS", 2)],
            ),
            "starless.fit has no image",
        ),
    ],
    ids=["size", "unsolved", "row-order", "no-image"],
)
def test_unusable_files_change_nothing(tmp_path, make_file, message):
    siril = unsolved_siril(tmp_path)
    with pytest.raises(tsp.PlateSolutionError, match=message):
        tsp.copy_plate_solution(siril, make_file(tmp_path), SHAPE)
    assert siril.header_sets == []
    assert not siril.solved


def test_a_header_siril_refuses_is_reported(tmp_path):
    siril = unsolved_siril(tmp_path, header_rejected=True)
    with pytest.raises(tsp.PlateSolutionError, match="Siril didn't accept"):
        tsp.copy_plate_solution(siril, solved_file(tmp_path), SHAPE)
    assert not siril.solved


def test_a_plate_solution_siril_doesnt_load_is_undone(tmp_path):
    siril = unsolved_siril(tmp_path, header_ignored=True)
    original = siril.get_image_fits_header()
    with pytest.raises(tsp.PlateSolutionError, match="didn't load the plate solution"):
        tsp.copy_plate_solution(siril, solved_file(tmp_path), SHAPE)
    assert siril.header_sets[-1] == original
    assert siril.get_image_fits_header() == original


def test_an_image_without_a_header_is_reported(tmp_path):
    siril = unsolved_siril(tmp_path)
    siril.get_image_fits_header = lambda: None
    with pytest.raises(tsp.PlateSolutionError, match="didn't provide the image's FITS header"):
        tsp.copy_plate_solution(siril, solved_file(tmp_path), SHAPE)
    assert siril.header_sets == []


# ----- the window ---------------------------------------------------------------------


def test_an_unsolved_image_offers_to_copy_a_plate_solution(open_window):
    driver = open_window(catalog={"solved": False})
    window = driver.window
    assert window.copy_solution_button.isVisible()
    assert window.star_source() == "image"
    assert "Plate-solve it in Siril, or copy the plate solution" in window.star_source_note.text()


@pytest.mark.parametrize("catalog", [{}, {"catalog_installed": False}], ids=["solved", "no-catalog"])
def test_a_solved_image_has_no_copy_button(open_window, monkeypatch, catalog):
    monkeypatch.setattr(tsp, "CATALOG_FILE_WAIT", 0.3)
    driver = open_window(catalog=catalog)
    assert driver.wait_until(lambda: driver.window.selection_count_label.text().endswith("selected"))
    assert not driver.window.copy_solution_button.isVisible()


def wait_for_check(driver) -> None:
    """
    Wait until a copied plate solution is kept or removed and the window's
    latest preview is done, without asking for another one.
    """
    window = driver.window
    assert driver.wait_until(lambda: window.pending_plate_solution is None)
    assert driver.wait_until(
        lambda: not window.timer.isActive()
        and window._preview_job_id in driver.previews
    )


def test_copying_a_plate_solution_switches_to_catalog_brightness(open_window, tmp_path):
    driver = open_window(catalog={"solved": False})
    window, siril = driver.window, driver.siril
    window.copy_plate_solution_from(solved_file(tmp_path))
    wait_for_check(driver)

    assert siril.solved
    assert window.star_source() == "catalog"
    assert window.catalog_unavailable_reason is None
    assert not window.copy_solution_button.isVisible()
    assert not window.star_source_note.isVisible()
    assert "copied the plate solution from starless.fit" in siril.logs[-1]
    assert window.statusBar().currentMessage() == "Plate solution copied from starless.fit."
    assert window.selection_count_label.text().endswith("selected")
    assert driver.messages == []


def test_a_plate_solution_the_stars_dont_line_up_with_is_removed(open_window, tmp_path):
    driver = open_window(catalog={"solved": False})
    window, siril = driver.window, driver.siril
    original = siril.get_image_fits_header()
    # Centered 90 px away from the image's true center.
    window.copy_plate_solution_from(solved_file(tmp_path, "other.fit", ra=150.03))
    wait_for_check(driver)

    assert not siril.solved
    assert siril.get_image_fits_header() == original
    assert window.star_source() == "image"
    assert window.copy_solution_button.isVisible()
    note = window.star_source_note.text()
    assert "The plate solution copied from other.fit was removed" in note
    assert "don't line up" in note
    assert any("was removed" in line for line in siril.logs)

    # A file that fits works afterwards: the failed catalog isn't remembered.
    window.copy_plate_solution_from(solved_file(tmp_path))
    wait_for_check(driver)
    assert siril.solved
    assert window.star_source() == "catalog"
    assert not window.star_source_note.isVisible()


def test_a_plate_solution_lining_up_only_flipped_is_removed(open_window, tmp_path):
    driver = open_window(catalog={"solved": False, "flipped": True})
    window, siril = driver.window, driver.siril
    window.copy_plate_solution_from(solved_file(tmp_path))
    wait_for_check(driver)
    assert not siril.solved
    assert window.star_source() == "image"
    assert "flipped vertically" in window.star_source_note.text()


def test_copy_errors_are_shown_and_change_nothing(open_window, tmp_path):
    driver = open_window(catalog={"solved": False})
    window, siril = driver.window, driver.siril
    window.copy_plate_solution_from(solved_file(tmp_path, size=(WIDTH, HEIGHT + 2)))
    assert len(driver.messages) == 1
    kind, text = driver.messages[0]
    assert kind == "warning"
    assert "Could not copy the plate solution" in text and "px" in text
    assert siril.header_sets == []
    assert window.pending_plate_solution is None
    assert window.copy_solution_button.isVisible()
    assert window.star_source() == "image"


def test_the_copy_button_asks_for_a_file(open_window, tmp_path, monkeypatch):
    driver = open_window(catalog={"solved": False})
    window, siril = driver.window, driver.siril
    path = solved_file(tmp_path)
    asked: list[str] = []
    answers = iter([("", ""), (path, "")])

    def choose(parent, caption, folder, file_filter):
        asked.append(folder)
        assert "*.fit" in file_filter
        return next(answers)

    monkeypatch.setattr(tsp.QFileDialog, "getOpenFileName", staticmethod(choose))
    window.copy_solution_button.click()
    assert siril.header_sets == []
    window.copy_solution_button.click()
    wait_for_check(driver)
    assert asked == [siril.workdir, siril.workdir]
    assert siril.solved


def test_closing_before_the_check_removes_the_copied_plate_solution(open_window, tmp_path):
    driver = open_window(catalog={"solved": False})
    window, siril = driver.window, driver.siril
    original = siril.get_image_fits_header()
    window.copy_plate_solution_from(solved_file(tmp_path))
    assert window.pending_plate_solution is not None
    window.close()
    assert not siril.solved
    assert siril.get_image_fits_header() == original
    assert "closed before the catalog stars were checked" in siril.logs[-1]
    assert os.path.basename(siril.workdir).startswith("siril_workdir")
