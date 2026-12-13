# StarStax

Stacking and star-aware processing for **Seestar S50** raw frames
(`Light_<object>_10.0s_IRCUT_*.fit` / `..._LP_...fit`), with a GUI.

Point it at a folder of raw lights, press **Stack**, and you get a processed
picture with automatic settings. A handful of sliders let you adjust the look.
Source folders are only ever read; everything is written to the output folder,
`Pictures\StarStax\<object>` by default.

## Running

```
pip install -r requirements.txt      # numpy, scipy, opencv-python, PySide6
```

* Double-click **StarStax.pyw** (no console window), or
* run **StarStax.bat** / `python -m starstax` (a console shows any errors).
  You can pass a folder or a stacked FITS on the command line to open it directly.

Typical workflow:

1. **Open raw folder…** and select e.g. `Seestar S50\Raw\M 81_sub`.
   Frames are grouped by filter, exposure and size. If a folder mixes IRCUT
   and LP frames, pick the group to stack.
2. **Stack**. Each frame is analysed, registered, graded and combined.
   The **Frames** table shows stars, FWHM, roundness, transparency, weight and
   why any frame was rejected. The linear stack is saved as FITS automatically.
3. Adjust the sliders on the right (they start at automatic values) and switch
   the **View** to inspect *Starless*, *Stars only*, *Star mask*, etc.
4. **Export…** to save a 16-bit TIFF plus a JPEG, a 16-bit PNG, or a JPEG on its own.

You can also **Open stacked image…** to process an existing linear stack: a
StarStax FITS, or a Seestar `Stacked_*.fit`.

## What it does

**Stacking** (multithreaded, memory use independent of frame count)

* Star detection on every frame; FWHM, roundness, background, noise.
* Rotation-invariant star-triangle registration, so alt-az field rotation and
  frames from different nights line up (similarity transform, RANSAC, then a
  refinement over all matched stars).
* Automatic rejection of cloudy, trailed or poorly focused frames, and
  weighting by noise, transparency and sharpness.
* Synthetic dark: a median of unregistered lights maps hot pixels and sensor
  pattern. The stars move between frames and the defects stay put, so no dark
  frames are needed. Per-frame cosmetic correction is applied on top.
* Edge-aware debayering (GRBG), photometric normalisation, cubic warping, and a
  two-pass weighted sigma-clipped mean that removes satellites, planes and
  cosmic rays.
* Optional **Bayer drizzle** (1×, 1.5× or 2×). Every raw sensor pixel is shrunk
  to a "drop" and placed on a finer output grid in its own colour, using the
  sub-pixel alignment of all the frames. The Seestar's tracking drift and field
  rotation supply the dithering this needs. You get tighter, rounder stars and a
  larger image with no debayer interpolation. Satellites are rejected exactly
  as in the normal stack.

**Processing** (star-aware)

* Robust polynomial gradient removal that ignores the target.
* Colour calibration on the stars, and background neutralisation.
* Stars are detected and masked, and a *starless* image is synthesised. The
  nebula or galaxy is stretched, denoised (non-local means), sharpened and
  saturated on its own. The stars are stretched separately, shrunk, de-haloed
  (the S50's blue/violet fringe) and screened back on top. Bringing up faint
  nebulosity therefore never bloats the stars.
* A colour-preserving arcsinh and midtones stretch with HDR-style highlight
  compression keeps galaxy cores from burning out.
* Colour noise reduction adapts to the signal. Faint areas, where colour can't
  be measured reliably, get heavy colour smoothing, so there are no blotches.
  Bright areas keep fine colour detail.
* Galaxy nuclei are recognised and kept in the galaxy rather than treated as
  stars. Each star is given its integrated colour, which removes the magenta
  rings caused by the S50 focusing green tighter than red and blue.

## Levers

| Group | Lever | What it does |
|---|---|---|
| Tone | Stretch | How strongly faint signal is lifted |
| | Highlight protection | Compresses bright cores |
| | Sky darkness | Black point of the background |
| Colour | Saturation, Temperature, Tint | Colour of the nebula or galaxy |
| | Green removal | Removes the OSC green cast (SCNR) |
| Detail | Noise reduction, Local contrast, Sharpening | Applied to the starless layer only |
| Stars | Star brightness, Star size reduction, Star colour | The star layer |
| | Blue halo fix | Neutralises coloured fringes around bright stars |
| | Star mask size | Grow it if halos remain in the starless view; shrink it if it eats detail |
| Background | Gradient removal, Gradient complexity | Lower them for nebulae that fill the frame |

Double-click a slider to reset it. **Auto** resets all of them for the current image.

Stacking options: auto-reject, quality weighting, hot-pixel/pattern removal,
*keep best N %*, rejection κ (lower rejects satellites more aggressively),
the number of threads, and **Drizzle** with its **Drop size** (pixfrac).

**When to drizzle:** use 2× when you have 100 or more frames, and lower the drop
size for sharpness or raise it if the result looks noisy. A 2× stack takes about
twice as long, and the image has 4× the pixels, so each slider change takes a few
seconds longer to render at full size. Processing adapts automatically: noise
reduction works at the native sensor scale, and blur radii scale with the
image. A drizzled image therefore looks like a normal one, only with finer
detail.

## Adding the Seestar's own stacks

The Seestar saves two folders per target:

* `M 81_sub`: the individual raw frames (`Light_*.fit`), but only when frame
  saving is switched on. Stack this folder.
* `M 81`: the Seestar's finished in-camera stacks (`Stacked_<N>_*.fit`), one per
  session. These exist even for nights whose raw frames were not saved.

After stacking, **Combine with Seestar stacks…** adds the light from those
extra nights. StarStax finds the Seestar stacks next to your raw folder and
pre-selects only the useful ones. It skips:

* stacks from the same session as your raw frames, which would count that light twice;
* stacks contained in a larger one, because the Seestar saves running totals;
* stacks taken with a different filter;
* stacks of a different target.

Each selected stack is aligned (field rotation between nights is handled),
flattened, matched in brightness and colour, weighted by its measured noise,
and blended in with feathered edges. The result is saved as a new
`…_combined_…fit` stack with a `.log` describing what went in.

Stacks record which nights they contain, so that check is exact. Stacks made
with an older StarStax don't. For those, StarStax looks for the raw folder:
the folder named in the stack's `.log`, the open raw folder (if it is the same
target), or the `_sub` folder next to the Seestar stacks you add. It then
treats every night in that folder as already in the stack. That may skip a
stack that would have added light, but it never counts light twice. If no raw
folder can be found, the dialog shows a red warning and you choose by hand.

> **This is not the same as stacking raw frames.** The Seestar's stacks were
> debayered, aligned and averaged inside the telescope, so StarStax cannot
> grade, weight or reject their individual frames, remove satellites or hot
> pixels from them, or drizzle them. They add signal (less noise, fainter
> outer detail) but not sharpness. Whenever you can, keep **frame saving**
> switched on in the Seestar app so every session has raw frames.

On the author's M81 data (113 min of raw frames plus 4 h of Seestar stacks),
background noise dropped by about 1.6× and star sharpness stayed the same
(FWHM 3.08 → 3.12 px).

## Command line

```
python -m starstax stack "D:\Seestar\M 81_sub" -o M81.fit --render M81.jpg
python -m starstax stack "D:\Seestar\M 81_sub" -o M81_dz.fit --drizzle 2 --pixfrac 0.75
python -m starstax combine M81.fit "D:\Seestar\M 81_sub" -o M81_combined.fit
python -m starstax process M81.fit -o M81.tif --set stretch=0.6 star_intensity=0.7
```
