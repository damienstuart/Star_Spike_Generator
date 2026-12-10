# Star Spike Generator

A Python script for [Siril](https://siril.org/) that adds diffraction spikes to
the stars of a stretched, stars-only image. You adjust the spikes against a
live preview, then send the result back to Siril as a single undoable step.

## Features

- 4, 6 or 8 spikes per star. In 6- and 8-spike patterns, alternating spikes
  can have a different length.
- Spike length follows each star's size. Spike color and brightness follow the
  star's own color and brightness.
- Spikes are equally bright at any angle and meet at the star without a bright
  blob in the center.
- Stars are detected once on the full-resolution image. Every preview
  resolution selects the same stars, with the same spike brightness, as the
  result sent to Siril.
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

## Installation

### Download

Download `Star_Spike_Generator.py` from the
[latest release](https://github.com/damienstuart/Star_Spike_Generator/releases/latest),
or directly with this link:
[Star_Spike_Generator.py](https://github.com/damienstuart/Star_Spike_Generator/releases/latest/download/Star_Spike_Generator.py).

From a terminal:

```sh
curl -LO https://github.com/damienstuart/Star_Spike_Generator/releases/latest/download/Star_Spike_Generator.py
```

The [releases page](https://github.com/damienstuart/Star_Spike_Generator/releases)
lists every version and its changes.

To run the development version instead, clone the repository. The `main`
branch can contain changes that are not yet released.

```sh
git clone https://github.com/damienstuart/Star_Spike_Generator.git
```

### Install in Siril

1. Put `Star_Spike_Generator.py` in a folder listed under
   **Preferences → Scripts** in Siril, or add the cloned repository's folder to
   that list.
2. Refresh the scripts list.
3. Run **Star_Spike_Generator** from the **Scripts** menu.

To update, replace `Star_Spike_Generator.py` with the file from a newer
release. Saved settings are stored separately and are kept.

## Usage

1. Load a stretched (non-linear) stars-only image in Siril, for example the
   star layer from StarNet.
2. Run the script. Detecting the stars takes a few seconds on large images.
3. Set **Minimum diameter** so that only the stars you want get spikes. Turn on
   **Highlight selected stars** to see which ones are selected.
4. Adjust the spike settings and review the preview. Hold Space to compare
   with the original.
5. Click **Send to Siril**. Use Siril's undo to revert it.

Every control has a tooltip with more detail.

## Controls

### Star selection

| Control | Range | Default | Effect |
|---|---|---|---|
| Minimum diameter | 1–300 px | 100 px | Stars at least this size get full spikes. Measured in full-resolution pixels, out to the faint edge of the star's halo. |
| Cutoff feather | 0.5–40 px | 40 px | Stars up to this much smaller than the minimum get fainter, shorter spikes. |
| Highlight selected stars | on/off | off | Tints the stars that get spikes green in the preview. |

### Spikes

| Control | Range | Default | Effect |
|---|---|---|---|
| Spike count | 4, 6, 8 | 4 | Number of spikes, evenly spaced around each star. |
| Angle | 0–120° | 0° | Rotation of the pattern, counter-clockwise. |
| Length | 2–600 px | 400 px | Spike length on the largest selected star, in full-resolution pixels. Smaller stars get shorter spikes. |
| Alternate length | 10–200% | 60% | Length of every second spike, relative to **Length**. Available for 6 and 8 spikes. |
| Width | 0–10 px | 3 px | Width of the spike lines in full-resolution pixels. 0 draws crisp one-pixel lines; larger values draw softer, wider lines. |
| Strength | 0–2 | 0.75 | Spike brightness. Each star's spikes are also scaled by the star's own brightness. |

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
reset it to its default.

The settings are stored in `~/.config/StarSpikeGenerator/settings.ini` on macOS
and Linux, and in `%APPDATA%\StarSpikeGenerator\settings.ini` on Windows.
Deleting the file restores the defaults.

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
