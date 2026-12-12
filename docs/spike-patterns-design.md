# Spike patterns and diffraction fringes

## Goal

Offer the spike patterns of the Hubble, James Webb (JWST) and Nancy Grace
Roman space telescopes next to the existing 4, 6 and 8-spike patterns, and an
optional fringe effect that gives spikes the beaded, color-banded look of
space-telescope images.

## Patterns

A **Pattern** list replaces **Spike count**. Each pattern is a table of arms:
a direction relative to **Angle** and a length ratio.

| Pattern | Arms at Angle 0 | Secondary length applies to |
|---|---|---|
| 4 spikes (Hubble) | 0°, 90°, 180°, 270° | — |
| 6 spikes | every 60° from 0° | arms 1, 3, 5 |
| 8 spikes | every 45° from 0° | arms 1, 3, 5, 7 |
| JWST (6 + 2) | main arms at 30°, 90°, 150°, 210°, 270°, 330°; short pair at 0° and 180° | the short pair |
| Roman (12) | 60°·k ± 12.5°, for k = 0…5 | — |

- **Hubble:** the four-vane spider holding the secondary mirror gives a cross,
  the same geometry as a Newtonian's.
- **JWST:** the edges of the hexagonal mirror segments give six spikes 60°
  apart. The two lower secondary-mirror struts run parallel to segment edges
  and strengthen four of them. The vertical strut gives the short horizontal
  pair. At Angle 0 the pattern matches JWST's usual orientation: a vertical
  main pair and a horizontal short pair.
- **Roman:** six struts, offset from the center rather than radial, each give a
  pair of spikes perpendicular to it: twelve spikes in pairs 25° apart, the
  pairs 60° apart. Measured from the diffraction pattern of the Roman Wide
  Field Instrument pupil mask in GalSim (`share/roman/RST_WIM_Filter_skinny_SCA_1.fits.gz`):
  12.6°, 47.6°, 72.0°, 108.4°, 132.8°, 166.8°, within 0.8° of 60°·k ± 12.5°.
- **Alternate length** becomes **Secondary length**, with the same saved
  value. It is enabled for 6 spikes, 8 spikes and JWST.
- **Angle** runs 0–180°, since the JWST pattern repeats only every 180°.

All arms of a pattern share the main arm's brightness; JWST's short pair looks
fainter because it is shorter and fades sooner.

## Renderer changes

- `spike_pattern_arms(pattern, secondary_ratio)` returns arm directions and
  length ratios. `draw_point_emitter_spikes` and `render_spikes` take the
  pattern instead of a spike count.
- The junction radius, where a star's own arms overlap, uses the smallest gap
  between neighboring arms (25° for Roman) instead of 360° divided by the
  count, and the width of a full-resolution line rather than the wider line
  a reduced preview draws. Beyond it a star's own arms are separate at full
  resolution, so reduced previews add back their overlapping light as they
  do for crossings of different stars. This keeps Roman's closely spaced
  arms from dimming quarter-size previews by 2.5%, and brings every pattern
  closer to full resolution.
- Full-resolution output for 4, 6 and 8 spikes, which is what is sent to
  Siril, stays bit-identical to the renderer in 1.1.0.

## Diffraction fringes

A diffraction pattern scales with wavelength: red light spreads farther than
blue, and the beads along a spike are spaced in proportion to wavelength. In
color images from space telescopes, spikes are therefore beaded near the star
and break into color bands farther out.

- **Fringes** (0–100%, default 0): depth of the bead pattern along each arm.
  At 0 the spikes look exactly as they do now.
- **Fringe spacing** (2–100 full-resolution px, default 40): bead spacing in
  green light.
- Each color channel's beads are spaced, and its arms lengthened, by its
  wavelength relative to green: red 1.18, green 1.00, blue 0.82
  (650/550/450 nm), with the difference from 1 scaled by Fringes. Each
  channel's brightness is divided by the same factor, so every channel
  carries the same total light: spikes stay neutral overall, slightly blue
  near the star and red toward the tips. Mono images get the beads only.
- The bead pattern averages to 1 along the arm, so Fringes changes the look
  but not the total spike light. Its depth is reduced by the spike width's
  blur, a half-pixel anti-aliasing blur, and the average over a pixel's
  footprint along the arm, and drops to 0 once beads are finer than a pixel.
  Beads too fine for a reduced preview therefore average out instead of
  producing moiré, and the preview keeps matching full resolution.

## Settings

- `spike_pattern`: `"4"`, `"6"`, `"8"`, `"jwst"` or `"roman"`. A settings file
  with only the old `spike_count` maps it to the matching pattern.
- `alternate_length` keeps its key for Secondary length.
- `fringe_strength` and `fringe_spacing` are new.

## Not modeled

- The intensity differences between JWST's spikes, which depend on strut widths
  the published images don't pin down; Secondary length controls the short pair.
- Roman's dashed spike structure, and Hubble's three primary-mirror pads, which
  add faint arcs rather than spikes.

## Tests

- 4, 6 and 8 spikes: output bit-identical to the current renderer.
- Each pattern: arm directions measured from the rendered image match the
  table, and Secondary length applies to the right arms.
- Fringes: total light per channel unchanged; at 0 the output is
  bit-identical; reduced previews match full resolution averaged down.
- Settings: old `spike_count` files load as the matching pattern; Secondary
  length is enabled only where it applies.
