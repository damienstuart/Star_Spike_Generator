# Telescope Spikes

A Python script for [Siril](https://siril.org/) that adds diffraction spikes to
the stars of a stretched image. On a plate-solved image the stars come from
Siril's star catalog, so a full image with nebulae and galaxies gets spikes
only on its stars. A stars-only image can instead have its stars detected in
the image. You adjust the spikes against a live preview, then send the result
back to Siril as a single undoable step.

## Features

- Spike patterns: 4, 6 or 8 spikes, or the patterns of the James Webb (JWST)
  and Nancy Grace Roman space telescopes; the 4-spike cross is Hubble's.
  Secondary spikes (every second spike of the 6- and 8-spike patterns, JWST's
  short pair) can have a different length.
- Optional diffraction fringes: beads along each spike that separate into color
  bands away from the star, as in space-telescope images.
- Two ways to choose stars:
  - **Catalog brightness** (plate-solved images): stars from Siril's local Gaia
    catalog, chosen and sized by magnitude. Nebulae, galaxies and other
    objects get no spikes, and close pairs the image can't separate get one
    set of spikes.
  - **Size in image** (stars-only images): stars detected in the image,
    chosen and sized by diameter.
- A stars-only image saved without its header, as some star-removal tools do,
  can take the plate solution from the original or starless image, so
  Catalog brightness works on it too.
- Spike color and brightness follow each star's own color and brightness,
  measured against its local background, so stars on bright nebulosity are
  measured correctly.
- Spikes are equally bright at any angle and meet at the star without a bright
  blob in the center.
- Stars are selected and measured once on the full-resolution image. Every
  preview resolution selects the same stars, with the same spike brightness,
  as the result sent to Siril.
- Optional mask painted with a lasso or a resizable brush, in exclude or
  include mode, with erase and undo.
- Preview with wheel zoom, panning and double-click to fit. Changing the
  preview resolution keeps the zoomed view. Hold Space to compare with the
  original image.
- Saves your settings on request and opens with them next time.
- Pixels the spikes do not touch go back to Siril bit-identical.

## Requirements

- Siril 1.4.0 or later, with Python scripting (sirilpy).
- scipy and PyQt6. The script installs both into Siril's Python environment
  on first run.
- For **Catalog brightness**: a plate-solved image and Siril's local Gaia
  catalog, which Siril's catalog installer script installs. Without them the
  script selects stars by size.

## Installation

### Download

Download `Telescope_Spikes.py` from the
[latest release](https://github.com/damienstuart/Telescope_Spikes/releases/latest),
or directly with this link:
[Telescope_Spikes.py](https://github.com/damienstuart/Telescope_Spikes/releases/latest/download/Telescope_Spikes.py).

From a terminal:

```sh
curl -LO https://github.com/damienstuart/Telescope_Spikes/releases/latest/download/Telescope_Spikes.py
```

The [releases page](https://github.com/damienstuart/Telescope_Spikes/releases)
lists every version and its changes.

To run the development version instead, clone the repository. The `main`
branch can contain changes that are not yet released.

```sh
git clone https://github.com/damienstuart/Telescope_Spikes.git
```

### Install in Siril

1. Put `Telescope_Spikes.py` in a folder listed under
   **Preferences → Scripts** in Siril, or add the cloned repository's folder to
   that list.
2. Refresh the scripts list.
3. Run **Telescope_Spikes** from the **Scripts** menu.

To update, replace `Telescope_Spikes.py` with the file from a newer
release. Saved settings are stored separately and are kept.

## Usage

1. Load a stretched (non-linear) image in Siril: a plate-solved image, with or
   without nebulae and galaxies, or a stars-only image such as the star layer
   from StarNet.
2. Run the script. On a plate-solved image it uses **Catalog brightness**;
   otherwise it detects the stars in the image, which takes a few seconds on
   large images.

   If the image lost its plate solution but another file of the same image
   has one, such as the original or the starless image saved by a
   star-removal tool, click **Copy plate solution…** under **Select stars
   by** and choose that FITS file. It must have the same size and crop. The
   script copies the plate solution into the image in Siril and switches to
   Catalog brightness. If the catalog stars don't line up with the image's
   stars, the copy is removed again and the image is left as it was. The
   image keeps the copied plate solution when you send the result.
3. Set **Magnitude limit** (Catalog brightness) or **Minimum diameter** (Size
   in image) so that only the stars you want get spikes. Turn on **Highlight
   selected stars** to see which ones are selected.
4. Adjust the spike settings and review the preview. Hold Space to compare
   with the original.
5. Click **Send to Siril**. Use Siril's undo to revert it.

Every control has a tooltip with more detail.

## Controls

### Star selection

| Control | Range | Default | Effect |
|---|---|---|---|
| Select stars by | Catalog brightness, Size in image | Catalog brightness | How stars are chosen. Catalog brightness needs a plate-solved image and Siril's local Gaia catalog; when either is missing, the reason shows below the control and Size in image is used. |
| Magnitude limit | 3–13 mag | 10 mag | Catalog brightness: stars at least this bright get full spikes. |
| Fade range | 0–2 mag | 0.5 mag | Catalog brightness: stars up to this much fainter than the limit get fainter, shorter spikes. |
| Length follows brightness | 0–100% | 40% | Catalog brightness: how much shorter the spikes of fainter stars are. 0% gives every selected star the full **Length**; 100% makes length follow the square root of the star's brightness, as diffraction spikes do in telescope images, so a star 5 magnitudes fainter gets spikes a tenth as long. |
| Minimum diameter | 1–300 px | 100 px | Size in image: stars at least this size get full spikes. Measured in full-resolution pixels, out to the faint edge of the star's halo. |
| Cutoff feather | 0.5–40 px | 40 px | Size in image: stars up to this much smaller than the minimum get fainter, shorter spikes. |
| Highlight selected stars | on/off | off | Tints the stars that get spikes green in the preview. |

The number of selected stars shows below the controls.

With Catalog brightness, each catalog star is placed on the image with Siril's
plate solution. If the brightest catalog stars don't line up with stars in the
image, for example after cropping or rotating a solved image, the script says
so and selects stars by size; solve the image again to use the catalog.

### Spikes

| Control | Range | Default | Effect |
|---|---|---|---|
| Pattern | see below | 4 spikes (Hubble) | Spike pattern around each star. |
| Angle | 0–180° | 0° | Rotation of the pattern, counter-clockwise. |
| Length | 2–600 px | 400 px | Spike length on the brightest (Catalog brightness) or largest (Size in image) selected star, in full-resolution pixels. Fainter or smaller stars get shorter spikes; with Catalog brightness, **Length follows brightness** sets how much shorter. |
| Secondary length | 10–200% | 60% | Length of the secondary spikes, relative to **Length**: every second spike of the 6- and 8-spike patterns, and JWST's short pair. |
| Width | 0–10 px | 3 px | Width of the spike lines in full-resolution pixels. 0 draws crisp one-pixel lines; larger values draw softer, wider lines. |
| Strength | 0–2 | 0.75 | Spike brightness. Each star's spikes are also scaled by the star's own brightness. |
| Fringes | 0–100% | 0% | Depth of the diffraction fringes. 0 draws smooth spikes. |
| Fringe spacing | 2–100 px | 40 px | Distance between fringe beads in green light, in full-resolution pixels. Available when **Fringes** is above 0. |

Patterns, at Angle 0:

| Pattern | Spikes |
|---|---|
| 4 spikes (Hubble) | A cross: horizontal and vertical. Hubble's four-vane secondary-mirror support, or a Newtonian's spider, gives this pattern. |
| 6 spikes | Every 60°, starting horizontal; every second spike at Secondary length. |
| 8 spikes | Every 45°, starting horizontal; every second spike at Secondary length. |
| JWST (6 + 2) | Six main spikes 60° apart with a vertical pair, from the edges of the hexagonal mirror segments, and a short horizontal pair at Secondary length, from the vertical strut. |
| Roman (12) | Twelve spikes in pairs 25° apart, the pairs centered every 60° starting horizontal; each of the six secondary-mirror struts gives one pair. |

**Fringes** imitate how diffraction depends on wavelength. Each spike is
beaded, and each color channel's beads are spaced, and its spikes lengthened,
in proportion to its wavelength, so the beads separate into color bands away
from the star and spike tips turn red. Every channel keeps the same total
light, so spikes stay neutral overall. Mono images get the beads only. Wider
spikes blur the beads, and beads finer than a preview pixel average out in
reduced previews.

### Saved settings

**Save settings** stores the current settings, and the window opens with them
next time. Until settings are saved, it opens with the defaults above. Saved
are the star selection, spike, preview resolution, mask mode, brush size and
mask overlay settings. The mask itself and **Enable mask** are not saved,
because a painted mask belongs to one image. Closing the window or sending a
result does not save anything.

- **Reset to defaults** sets every control to its default.
- **Reset to saved** returns every control to the saved settings.

Both turn the mask off but keep the painted mask. Double-click a slider to
return it to its saved value, or to its default if no settings have been
saved.

The settings are stored in `~/.config/TelescopeSpikes/settings.ini` on macOS
and Linux, and in `%APPDATA%\TelescopeSpikes\settings.ini` on Windows.
Settings saved by Star Spike Generator, the script's previous name, in the
`StarSpikeGenerator` folder next to it, are copied into this file when it
doesn't exist yet. Deleting the file, and that older folder if present,
restores the defaults.

### Mask

The Mask section is collapsed and off by default. Check **Enable mask** to
open it and apply the painted areas. Unchecking it ignores the painted areas
without discarding them.

| Control | Effect |
|---|---|
| Mode | **Exclude painted areas** keeps spikes out of the painted areas. **Include only painted areas** adds spikes only there. |
| Tool | **Pan** moves the view. **Lasso** paints a freehand outline. **Brush** paints with a round brush. Hold Cmd/Ctrl to pan with Lasso or Brush selected. |
| Paint | **Add** paints the mask. **Erase** removes it. |
| Brush size | 2–1000 px, in full-resolution pixels. |
| Undo / Clear | Undo the last mask edit, or clear the whole mask. A clear can be undone. |
| Show mask overlay | Shows the painted areas in blue. |

### Preview

| Control | Effect |
|---|---|
| Fit to viewer | Fits the whole image in the viewer. |
| Preview resolution | 1200 px to full resolution; 2400 px by default. Lower resolutions update faster and select the same stars. When zoomed in or out, changing it keeps the same view. |
| Show original | Shows the original image until clicked again. |

## Keyboard and mouse

| Input | Action |
|---|---|
| Hold Space | Show the original image while held. |
| Mouse wheel | Zoom in and out, keeping the point under the pointer in place. |
| Double-click | Fit the image to the viewer. |
| Left drag (Pan tool) | Pan. |
| Middle drag | Pan with any tool. |
| Cmd/Ctrl + drag | Pan with any tool. While Cmd/Ctrl is held, the cursor shows the pan hand. |
| Option/Alt + drag | Erase with the lasso or brush (adds when **Erase** is selected). |
| `[` and `]` | Shrink or enlarge the brush. |
| Cmd/Ctrl+Z | Undo the last mask edit. |

The mask shortcuts work while the mask is enabled.

## Running the tests

The tests run outside Siril. They use a stand-in for `sirilpy` and render Qt
offscreen, so they need neither Siril nor a display.

```bash
python3 -m venv .venv
.venv/bin/pip install -r tests/requirements.txt
.venv/bin/python -m pytest tests
```

- `tests/test_processing.py` covers star selection, spike geometry and
  brightness, masks, and image handling.
- `tests/test_window.py` operates the window with simulated mouse and keyboard
  input: settings, mask editing, double-click to fit, Space, and sending to
  Siril.

Tests marked as expected failures (xfail) document known limitations.

## Credits

Based on Aster (Star Cosmetic Enhancement) by Panagiotis Stefos, licensed
GPL-3.0-or-later. Star detection and measurement, the spike shape and the
overall application structure come from Aster.

## License

Copyright (C) 2026 Damien Stuart. Portions copyright (C) Panagiotis Stefos.

Licensed under the GNU General Public License v3.0 or later. See
[LICENSE](LICENSE).
