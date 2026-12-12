# Catalog brightness: design

Status: phase 1 implemented on the `catalog-mode` branch and confirmed in
Siril on the processed IC 1396 image.

## Goal

Add spikes to stars in plate-solved images that also contain nebulae, galaxies
and other objects, using a star catalog to decide what is a star, where it is,
and how bright it is. Size in image, which decides what a star is from the
image itself, needs a stretched stars-only image.

## What the catalog probe established

Measured with `Catalog_Probe/SSG_Catalog_Probe.py` on a plate-solved IC 1396
image (7692 × 4347 px, 1.12″/px, stretched, bottom-up FITS):

- `conesearch <mag> -cat=localgaia -out=<file>` returns Siril's local Gaia
  catalog in about 0.1 s, offline. CSV columns: `ra, dec, pmra, pmdec, mag,
  teff, source_id` (decimal degrees, G magnitude, temperature in K).
- `radec2pix(ra, dec)` returns x, y measured from the top-left corner of the
  image as Siril displays it, with pixel centers at .5. In the script's
  top-down array: `row = y - 0.5`, `col = x - 0.5`.
- After that half-pixel shift, catalog positions are a median 0.25 px from the
  measured star cores (95% within 0.79 px). No correction against the image is
  needed.
- Magnitude 11 selected 181 stars in a 3.3 square-degree Milky Way field.

Measured with `Catalog_Probe/SSG_Catalog_Checks.py` on the processed
IC 1396 image (7192 × 4345 px):

- conesearch writes to an absolute path in a temporary folder.
- conesearch draws a marker on Siril's display for every star it finds, and
  switches Siril's annotation display on, which shows the tags of the
  annotation catalogs. `clearstar` doesn't remove the markers: it clears
  detected stars, while conesearch keeps its results in Siril's temporary
  annotations, which `show -clear` empties. Nothing a script can run switches
  the annotation display off.
- In Siril's source, conesearch draws nothing and leaves the annotation
  display alone while a command script (`.ssf`) runs; it still writes its
  results file. A command sent from sirilpy goes through Siril's command
  processor, which runs `@file.ssf` as a command script, unless another
  command script is running.
- The local Gaia catalog goes to magnitude 16.2. Stars in the field: 175 to
  magnitude 11, 964 to 13, 4,904 to 15, 7,331 to 16. Searching to magnitude
  20 took 0.18 s, and `radec2pix` takes 0.016 ms per star.
- The bright-star catalog (`-cat=bsc`) is online only (VizieR), and timed out.
  The local Gaia catalog includes the field's brightest star (magnitude 5.66).
- Siril's own star detection found 31,000 stars, and magnitudes measured on a
  stretched image are compressed. The image alone can't say which stars are
  truly bright; the catalog can.

## How it works

1. **Load the catalog once,** on the worker thread, the first time Catalog
   brightness is used: run `conesearch` down to magnitude 15, the faintest the
   controls can select (limit 13 + fade 2), read the CSV, convert each star
   with `radec2pix`, and keep the stars on the image. conesearch runs inside a
   two-line command script (`requires`, `conesearch`), so it leaves Siril's
   display untouched. If Siril can't run the script, conesearch runs directly
   and `show -clear` removes its markers; the annotation display then stays
   on. Changing the magnitude controls only filters the list; it never
   searches again. sirilpy serializes its requests, so the worker can call
   Siril.
2. **Check the plate solution against the image.** The 20 brightest catalog
   stars must land on star cores: the brightest pixel within 3 px is at least
   5 noise units above a local background ring and, within 2% of the star's
   contrast, the brightest pixel around the star's core (saturated cores vary
   by a fraction of a percent). If fewer than 60% do, the vertically flipped
   frame
   is tried (top-down FITS files); if neither works, Catalog brightness is
   unavailable with a message to solve the image again.
3. **Measure each star at its catalog position,** against the median of a ring
   that starts just outside a small star and moves out with the star's core,
   so stars on bright nebulosity and stars with large halos are both measured
   above their surroundings:
   - brightness: peak above the ring, as a share of the headroom above it;
   - color: the star's flanks (15–85% of its peak) with the ring's color
     removed, so nebulosity doesn't tint the star;
   - core radius (half the peak) and extent radius (15% of the peak).
4. **Merge stars the image can't separate.** In brightness order, every fainter
   catalog star within a kept star's core radius + 3 px is folded into it:
   one set of spikes at the brighter star's position, with the combined
   magnitude. Resolved pairs keep separate spikes, as real optics would
   produce.
5. **Select stars by catalog magnitude.** Every star at or brighter than
   **Magnitude limit** gets the full effect; stars up to **Fade range**
   magnitudes fainter fade in smoothly. This mirrors how Minimum diameter and
   Cutoff feather work in Size in image.
6. **Size spikes by catalog brightness.** Spike length scales with the star's
   flux relative to the brightest selected star:
   `size = max(F / F_brightest, 2 ** -10) ** p`, where `F = 10 ** (-0.4 * mag)`
   and **Length** is the length for the brightest star. **Length follows
   brightness** sets `p`: 0 at 0%, where every selected star gets the full
   Length, up to 0.5 at 100%, where length follows the square root of
   brightness as diffraction spikes do in telescope images. The default, 40%,
   gives `p = 0.2`. The floor sizes stars more than about 7.5 magnitudes
   fainter than the brightest as if they were exactly that much fainter.
7. **Draw, blend and mask as in Size in image.** Spike drawing, Screen
   blending, the mask, the viewer and the preview are shared.

Spikes start at the catalog position, not a measured centroid. That keeps
spikes on the true star even when a neighbor or nebulosity skews the image.

## Code structure

- **Star sources.** `DetectedStars` (Size in image) and `CatalogStars`
  (Catalog brightness) provide the same interface: `selection_weights(...)`
  with their own controls, `emitters(weights, shape)` and
  `pixel_selection(weights, shape)` at any working resolution.
- **Emitters** are `(row, column, brightness, color, size, weight)`. Each
  source computes `size` (0–1, relative to its longest-spiked selected star);
  the renderer only scales arm lengths by it. Size in image keeps its formula,
  `0.30 + 0.70 * (d / d_max) ** 0.70`, over the selected stars. Masked stars
  still count as selected, so masking a star doesn't change other stars'
  spike lengths.
- **`render_spikes(base_rgb, stars, weights, ...)`** renders the stars that
  `weights` selects.
- **Catalog search** (`search_catalog`, `catalog_star_positions`): a command
  script in a temporary folder runs conesearch, which writes its results
  there, or to Siril's working directory when the temporary path contains
  spaces. The results file is deleted after reading. The script runs
  asynchronously, so the results file is read once it stops growing.
- **Worker.** Builds only the star source in use, on first use. Catalog
  brightness skips full-resolution star detection. A catalog failure is kept,
  reported to the window once, and the window switches to Size in image.

## Interface

In the **Star selection** section:

- **Select stars by:** *Catalog brightness* or *Size in image*.
  - Catalog brightness is unavailable when the image isn't plate-solved, the
    catalog can't be loaded, or its stars don't line up with the image. The
    item is disabled, and the reason shows below the control and in the item's
    tooltip.
  - The saved choice is the user's own. While Catalog brightness is
    unavailable, Size in image is used without changing the saved choice.
- Catalog brightness shows **Magnitude limit** (3–13 mag, default 10) and
  **Fade range** (0–2 mag, default 0.5).
- Size in image shows **Minimum diameter** and **Cutoff feather**.
- A line under the controls shows how many stars are selected.
- **Highlight selected stars** works with both: catalog stars are tinted with a
  disc out to each star's extent radius.
- The input note follows the star source: a plate-solved image, or a stars-only
  image.

Saved settings: `star_source`, `magnitude_limit`, `magnitude_fade`.

## Plate solution from another file

Some star-removal tools save the stars-only image without a FITS header, so it
loses the plate solution its source image had. Siril's StarXTerminator script
writes the stars image with no header; the starless image keeps it because it
replaces the loaded image's pixels.

- While the image isn't plate-solved, **Copy plate solution…** shows below the
  reason. It reads the header of a FITS file (plain, gzip, or tile-compressed
  `.fz`), which must be plate-solved and match the image's size and row order.
- The image's own header, from `get_image_fits_header()`, keeps all its other
  keywords; its plate-solution keywords (WCS, SIP terms, `PLTSOLVD`, and
  Siril's image-center keywords) are replaced by the file's. sirilpy's header
  string ends with Siril's C string terminator, which is dropped: Siril reads
  a header string sent back only up to its first NUL, so cards after it would
  be ignored. The result goes
  back with `set_image_metadata_from_header_string()`, from which Siril
  rebuilds the plate solution (`read_fits_header` → `load_WCS_from_fits`).
- The window then switches to Catalog brightness. The copy is kept only when
  the catalog stars load and line up in the image's own frame. If loading
  fails, the stars line up only in the flipped frame, or the window closes
  before the check, the image's previous header is restored and the reason
  shown and logged.
- The result sent to Siril keeps the copied plate solution.

## Phase 2, if wanted after using phase 1

- Spike color from the catalog temperature (`teff`) for stars whose saturated
  cores sample as white.
- Online catalogs (Gaia, Tycho-2) when the local catalog isn't installed,
  loaded in the background because servers can take over a minute to fail.

## Testing

- **Processing tests** (`tests/test_catalog.py`): CSV parsing; catalog search
  with and without absolute output paths, leaving no files behind; a missing
  local catalog; bounds filtering; positions; the flipped frame; a catalog that
  doesn't line up; merging; local-background brightness and color; large
  stars; magnitude weights; size curve; preview resolutions; no spikes on a
  galaxy that isn't in the catalog; highlight discs; rendering with a mask.
- **Window tests:** a plate-solved fake Siril with `pix2radec`, `radec2pix`
  and `conesearch`. Default to Catalog brightness, unavailable without a plate
  solution, fallback when the local catalog is missing, switching sources, the
  selected-star count, saved settings, and sending to Siril.
- **Size in image** output is bit-identical to version 1.1.0 without a mask.
- **Outside Siril:** the processed IC 1396 image, with `radec2pix` positions
  saved by the probe: 20 of the 20 brightest stars pass the frame check (1 of
  20 flipped), 100 stars selected at the defaults, none on the nebula's dark
  globules or edges.
- **In Siril:** the IC 1396 full image with Catalog brightness, and a
  stars-only image with both sources.

## Confirmed in Siril

- The command-script search found 4,904 stars to magnitude 15 in 240 ms on
  the processed IC 1396 image, without markers or annotation tags on Siril's
  display.
- `show -clear` removes the markers of a direct conesearch.
- Copy plate solution gave the stars image saved by Siril's StarXTerminator
  script the plate solution of its starless image, and Catalog brightness
  then worked on it.
