# KARIOS CHANGELOG

## Unreleased

### breaking changes

- Python 3.9 is no longer supported: KARIOS requires Python 3.10 or newer. setuptools 84.1.0,
  needed to fix CVE-2025-47273, CVE-2026-59890 and GHSA-xmj3-9gf7-h52w, requires Python 3.10.

### New features

- **Block-reduce a finer reference onto the monitored grid**: a reference finer than the
  monitored image by an integer factor on the same grid, such as a Sentinel-2 10 m band against
  a Landsat image reframed at 30 m on the same tile, is now reduced by block averaging, as
  sen2like does (`block_reduce` mean, rounded), instead of being rejected as incompatible. It
  only applies when exact, without resampling; otherwise the error tells why. On by default:
  `--no-reference-reduction`, or `processing_configuration.image_downsampling.reduce_reference:
  false`, rejects such a pair as before, and the error then says the reduction would apply.
- **Precision on ZNCC-confirmed displacements**: `processing_configuration.accuracy_analysis`
  gets `zncc_threshold` (`null` by default, no change). When set, the statistics (RMSE, CE90,
  CE95, circular error plot) only use the key points whose patches have a ZNCC at least equal
  to it, on top of `confidence_threshold`. On a Landsat-8 / Sentinel-2 pair, 0.6 keeps 84 % of
  the key points and removes nearly all outliers. `summary.json` gets `zncc_threshold` and
  `statistics.num_points`, the number of key points the statistics use.
- **Configurable circular error levels**: `processing_configuration.accuracy_analysis` gets
  `ce_levels`, the circular error levels in percent to compute and report (`[90, 95]` by
  default, no change), and `karios process` gets `--ce-levels 90,95,99.7` to override it for one
  run. Each level is in the console summary, the HTML report, the circular error plot (a circle,
  a radial error marker of the same color, a text line) and `summary.json`, as `ce99.7` for
  99.7; `ce90` and `ce95` stay in `summary.json` whatever the levels. The API's
  `AccuracyAnalysis` gets `ce`, the circular error by level. A level not strictly between 0 and
  100 is rejected when the configuration is loaded.
- **Configurable plot value ranges**: `plot_configuration.overview` gets `shift_vmin` /
  `shift_vmax` for the radial error colorbar and `theta_vmin` / `theta_vmax` for the angle
  error colorbar (still -180 / 180 by default), and `plot_configuration.ce` gets
  `ce_scatter_limit` for the axes of the circular error scatter plot, which stays centered on
  zero. All are optional: older configuration files keep the previous behaviour. A minimum not
  below its maximum, or a limit not above zero, is rejected when the configuration is loaded.
  They replace the 3.0.0 keys `shift_axes_min_limit`, `theta_min_limit`, `theta_max_limit`,
  `ce_auto_limit` and `ce_axes_limit`, which are still accepted with a deprecation warning.

### Performance

- **Laplacian rescale without float64 temporaries**: with the default `laplacian_power` of 1,
  the rescaled Laplacian only depends on the sign of the response, so its percentile and its
  full-tile float64 copies are no longer computed. Same output; on the end-to-end test pair
  (two Sentinel-2 10 m tiles) the run takes 34 s instead of 40 s and peaks at 1.44 GB instead of
  1.95 GB.
- **Faster 16-bit tiles**: the min/max stretch of 16-bit images goes through a lookup table
  instead of three full-tile float64 temporaries (1 GB on a 10980 px tile), and the binary
  Laplacian rescale uses OpenCV's multithreaded compare. Same bytes; on a Sentinel-2 L1C/L2A
  10 m pair the two steps take 0.9 s instead of 7.1 s.
- **Faster mosaic, overlay and key point raster**: same pixels, sooner. On a Sentinel-2 10 m
  pair, `--mosaic-tile-size` adds 5.6 s to a run instead of 13 s, `--generate-overlay` 6.8 s
  instead of 9.7 s, and `--generate-intermediate-product` with `--generate-key-points-mask`
  2.6 s instead of 8 s. 8 and 16-bit images are equalized through a lookup table, the
  checkerboard and its tints are built without full-size temporaries, the lossless PNG written
  when Pillow has no AVIF uses zlib level 3 (3% larger, 35% faster), and `kp_delta.tif` is
  written by blocks of rows, both bands at once, which also halves its size.
- **Faster error overview**: the monitored and reference images of `01_overview.png` are
  area-averaged to twice the size they are drawn at before matplotlib resamples them, instead of
  converting and resampling every pixel of the input. Their contrast is still computed on every
  pixel, and the axes keep full resolution pixel coordinates. A displayed pixel is hidden as
  invalid when any pixel it covers is, so small invalid areas now look a little larger than
  before rather than disappearing.
- **Percentiles from a histogram**: the overview contrast and the low dynamic range check take
  the percentiles of 8 and 16-bit unsigned images from their histogram rather than from a sorted
  copy of their pixels: same values, bit for bit. Together with the overview change, the
  end-to-end test pair runs in 28 s instead of 35 s, and the report generation peaks at about
  0.65 GB instead of 1.5 GB.
- **Faster patch scores**: the mutual information bins of 8-bit patches come from a table of
  the 256 values of each patch instead of being computed for every pixel, 5 times faster, and
  the other types bin in place, 1.3 times faster. Same bins, so the same scores.
- **Faster 16-bit patch scores**: 16 and 32-bit patches are binned through one table of the
  values each patch spans, from its minimum to its maximum, when those hold fewer values than the
  patches hold pixels. On a Sentinel-2 10 m JPEG 2000 pair the spans hold 10 times fewer values,
  and the scores take 2.4 s instead of 3.5 s. Same bins, so the same scores.
- **Tiles matched in parallel**: `processing_configuration.klt_matching` gets `tile_workers`
  (`1` by default, no change), the number of tiles matched at the same time in parallel
  threads. Results and their order do not depend on it. On a Sentinel-2 10 m pair cut in 16 tiles,
  2 workers take the matching from 16 s to 12 s, for 0.8 GB instead of 0.7 GB.
- **Large shift detection in 2.7 GB instead of about 10 GB**: `--enable-large-shift-detection`
  computes the same phase correlation shift as `skimage.registration.phase_cross_correlation`,
  but from real FFTs (half spectra), in place, on all cores, and without the error metrics
  KARIOS does not use. On a pair of Sentinel-2 10 m bands it takes about 4 s and 2.7 GB, where it
  needed about 10 GB and was killed on a machine with 8 GB free. Same shifts as skimage on all
  the cases tested.
- **Automatic Laplacian kernel size without the memory blow-up**: `laplacian_kernel_size: "auto"`
  tried its 25 kernel pairs in as many threads as the machine allowed, for no speed gain since
  OpenCV already uses every core, and with up to 6 times the memory, mostly freed memory kept by
  the per-thread allocator. The pairs are now tried one after the other, with the same results:
  on Sentinel-2 10 m tiles cut in 2745 px, 0.75 GB instead of 5 GB, in the same time; with the
  default configuration, 4.7 GB where it was killed above 6 GB.
- **Tiles read from the loaded image**: once an image is in memory, the matcher copies its tiles
  from it rather than decoding the file again, with the same pixels. On the 8-bit JPEG test pair
  this saves only 0.65 s a run; on slower-to-decode files such as JPEG 2000 it saves more.

### Fix

- **CE plot color scale explained** ([#8](https://github.com/telespazio-tim/karios/issues/8)):
  the color bar of the circular error scatter plot is labelled "Key point density": each key
  point is colored by the number of key points in its cell of a 10 x 10 grid over the
  displacements. The density is no longer negative (the interpolating spline undershot near
  sparse cells), and the key points with the largest displacements are drawn again: out of the
  grid cell centers they got no color and were left out of the plot.
- **Output names from `.` and `..`**: an input named only with dots (`.`, `..`, `/data/..`) gave
  the name `.` or `..`, a directory name, to the outputs derived from it; it now gives `unnamed`.
  Found by the new fuzz target.

### CI/CD

- **Markdown linter**: `markdownlint-cli2` checks every Markdown file (README, CHANGELOG, site
  sources...) in a pre-commit hook and in the new *Markdown Lint* workflow, with the rules set in
  `.markdownlint-cli2.yaml`. Existing files were fixed accordingly.
- **Link checker**: `lychee` checks the links of every Markdown file, local files and anchors in a
  pre-commit hook, external URLs too in the new *Links* workflow (also run weekly). Fixed the
  broken links found: the README *Software User Manual* link, pointing to a deleted branch, the
  four images of the site home page (`.PNG` files referenced as `.png`), and the heading anchors
  of the site quickstart (`myst_heading_anchors`).
- **Fuzzing**: Atheris fuzz targets for the input file name sanitizing and the 3.0.0 plot key
  mapping (`fuzz/`), run for 2 minutes each by the new *Fuzzing* workflow on changes to that code
  and weekly.
- **Signed releases**: the release workflow signs the release ZIP with Sigstore (attached as
  `.sigstore.json`) and records a GitHub build provenance attestation for the ZIP and the wheel.
  Releases are immutable once published.
- **Pinned dependencies**: GitHub Actions are pinned to commit hashes, pip installs in the
  workflows use hashed lock files (`ci/*.txt`, `site/requirements-lock.txt`), and the test
  Docker image is pinned by digest. Dependabot keeps them up to date.

## 3.0.0 [20261113]

### breaking changes

- `AccuracyAnalysis` (API) gets the fields `rmse`, `min_error`, `max_error`, `std_dev` and
  `num_points`, required by the constructor; code building it by hand must pass them. They are
  NaN (`num_points` 0) when no point is confident. Used by the QGIS plugin.
- `karios process` and `karios align` exit with status 1 on error; they always exited with 0.
- Inputs that read other data are refused: network paths (`/vsicurl`, `/vsis3`, `http://`...), VRT
  and web-service rasters, and OGR VRT, WFS, database and GPSBabel vector masks. Convert them to a
  plain file first.
- `get_filename` sanitizes the names it returns: path traversal sequences are removed, characters
  other than letters, digits, `_`, `.` and `-` become `_`, Windows reserved names get a `safe_`
  prefix. The output folders of inputs with spaces or special characters are named differently.
- Images in a geographic CRS or on a rotated grid are measured in pixels, unless
  `--input-pixel-size` is given (see Fix).

### Security

- **HTML report escapes user values**: file names, title prefix, configuration values and product
  names went unescaped into text and `href`/`src` attributes, so an image named
  `<svg onload=...>.tif` ran script when `report.html` or `chips.html` was opened. Paths in links
  are now percent-encoded segment by segment, which also fixes names with spaces, `#` or `?`.
- **Dangerous inputs are refused before opening**: a `.tif` that was really a VRT could map any
  local file into pixels, or make network requests. See breaking changes.
- **`karios align` quotes the printed `gdalwarp` command** (`shlex.quote`), so a reference named
  like `$(touch pwned).tif` cannot run in the shell it is pasted into.
- **File name sanitization** in `get_filename` (see breaking changes).

### New features

- **Coarse-to-fine matching** (`--enable-coarse-to-fine`, off by default): descends the image pyramid explicitly instead of letting OpenCV recurse its own.
  Each level runs without internal recursion and passes down a displacement field fitted to
  that level's reliable points, so key points near data edges inherit a usable starting guess
  rather than a broken one. On four scenes (SPOT5, Landsat-8/Sentinel-2, MSS terrain,
  Sentinel-2 10980²) it produced 20-100% more key points, far better coverage at data edges,
  and lower dispersion, for 1.4-1.6x the matching time and no extra memory. Not compatible
  with `laplacian_kernel_size: "auto"`, which is rejected when the matcher is built, nor with
  `--enable-large-shift-detection`: both remove a coarse displacement, so combining them would
  correct it twice.
- **Configurable pyramid depth** (`klt_matching.maxLevel`, default `1`): previously a source
  constant. In the default matching mode this is the parameter that most affects results, since
  the lost edge band scales as `(matching_winsize / 2) * 2**maxLevel`.
- **Laplacian options**: `laplacian_kernel_size: "auto"` picks the best kernel per image (the choice
  is written back to the output configuration and shown in the report);
  `laplacian_invert_polarity` (`false` / `true` / `"auto"`) inverts the monitored pixels so that
  cross-sensor or signed-elevation pairs with opposite feature polarity can match, `"auto"` running
  each tile both ways and keeping the better inlier ratio; `--laplacian-power` (0-1, default 1)
  tunes the Laplacian binarization, 1 being near-binary, robust to gain and contrast differences
  between sensors, and 0 a continuous signal.
- **Vector mask, DN value filtering (`--no-value`) and no-data**: the no-data value declared by
  each raster band is applied automatically, in the matching mask, the post-match DN filter and
  the overview plot.
- **Mutual information**: the normalized mutual information (NMI) is computed next to the ZNCC for
  each key point; ZNCC and both mutual informations are computed in a single pass.
- **Key point image chips** (`--generate-kp-chips`): raw and Laplacian chips of each selected key
  point shown side by side in the *Chips* tab, with ZNCC and NMI, a sort bar and an XOR difference
  on hover. Chips are georeferenced and packed into one `sprite.png` per folder (`sprite_idx`
  column of `chips.csv`): about 4 PNGs instead of 400 for 100 key points.
- **Optional downsampling of the inputs** (`image_downsampling.ratio`, default `1`, off): monitored
  image, reference and mask are reduced by an integer factor with `block_reduce(np.nanmean)`,
  no-data excluded from each block, before any other processing.
- **`--debug` coverage plot** (`05_coverage.png`): key point density, empty cell ratio and
  per-cell mean KLT score, ZNCC and NMI.
- **New HTML report**: Summary / Products / Mosaic / Overlay / Chips tabs, the full processing
  configuration in a collapsible block, inlined branding assets.
- **DEM elevation in the CSV output**: when a DEM is given, the `KLT_matcher_*.csv` file gets an
  `alt` column with the DEM elevation at each key point. Resuming (`--resume`) from a CSV written
  without a DEM adds the column.

- **Checkerboard mosaic** (`--mosaic-tile-size`, `0` by default, which disables it): mosaic
  at native resolution alternating tiles of the given size in pixel from the reference image, in
  blue, and the monitored image, in red, so misregistration shows as features broken at the tile
  edges. Each image is histogram equalized to 8 bit on its own, which gives both the same
  contrast whatever their sensor; zero fill and pixels hidden in the overview plot are black and
  left out of the histogram. Written as `05_mosaic.avif`, or lossless `.png` when Pillow lacks
  AVIF support, and displayed in a new *Mosaic* tab of the HTML report.
- **Color overlay** (`--generate-overlay`): the monitored image in the red channel and the
  reference in the green and blue ones, equalized like the mosaic, where aligned features are
  gray and shifted ones fringed in red and cyan. Written as `06_overlay.avif` and displayed in a
  new *Overlay* tab of the HTML report.
- **`karios align` applies one alignment to the other bands of a product**: aligning each band
  of one product separately gives slightly different homographies, so the aligned bands no
  longer overlay. `karios align` now also writes `<mon_stem>_global_alignment.json`, the
  homography with the georeferencing prior and the grids it relates. `--apply-to BAND`
  (repeatable) warps other bands by the alignment estimated on the monitored image, and
  `--load-transform JSON` warps an image by a saved alignment instead of estimating one, without
  a reference. A band on the aligned band's grid comes out on the same output grid, pixel for
  pixel; a band on another grid, like a 20 m band of a 10 m product, is placed on the aligned
  band by their georeferencing and keeps its own grid and CRS.
- **Matching confidence in `karios process`**: KLT returns key points even between unrelated
  images, and the statistics computed on them looked like a measurement (a 60 px CE90 on two
  areas of a Sentinel-2 tile). The run now rates its confidence from the median ZNCC of the
  confident key points, the share moving like their neighbours and the share of detected corners
  KLT keeps, which separate related from unrelated pairs by an order of magnitude (0.85 / 0.97 /
  0.39 against 0.04 / 0.06 / 0.033 on the test pair), and gives a verdict: reliable, doubtful
  or unreliable. It is printed in the console summary, shown on the HTML report's summary page,
  and written with the statistics to a new `summary.json`; the exit status is unchanged. Without
  any key point above the confidence threshold, the statistics are now undefined instead of
  failing the run on an empty CE90 computation.

### Fix

- `is_compatible_with` accepts the same CRS written with different WKT, and no longer crashes on a
  missing spatial reference.
- The report forces the Agg matplotlib backend; the CI declares rasterio as a conda dependency for the rasterio e2e test.
- **`karios align` writes the original pixel values**: the aligned image was resampled by
  bilinear interpolation, which blends neighbouring pixels into values the sensor never measured.
  It is now resampled by nearest neighbour. The images warped for the estimation keep bilinear
  interpolation: nearest neighbour there rounds the starting estimate to whole pixels, and ECC
  refining a start 0.7 px off landed 0.4 px from the truth instead of 0.03 px.
- **`karios align` recovers large georeferencing errors between images of different
  resolutions**: SIFT ran on both whole images at native resolution, so a monitored image 7x
  finer than the reference had keypoints of details the reference cannot show, and its small
  footprint left most reference keypoints without a counterpart (166 of 5000 on a
  PhiSat/Sentinel-2 pair); ECC, which only corrects a few pixels, could not recover a
  georeferencing 5 km off either, and the highest ECC score then picked a -144° rotation from 5
  RANSAC inliers. With a geotransform prior, matching now runs at the coarser resolution on the
  reference cropped around the monitored footprint, a correlation search corrects the prior's
  translation as an extra ECC start, implausible estimates are rejected, and the others compare
  on common pixels. On that pair: 26/42 RANSAC inliers instead of 5/15, and `karios process` on
  the output measures 794 key points with a 0.6-0.7 px spread and a 0.1 px mean shift, against
  65 with 2.4-3.3 px for ECC from the georeferencing alone. The prior now also maps pixel
  centers, as OpenCV does, instead of the geotransform's pixel corners.
- **`karios align` keeps the monitored resolution**: the aligned monitored image was written on
  the reference's grid, so a 4 m PhiSat image aligned on a 30 m Sentinel-2 tile came out at
  30 m, downsampled 7x by bilinear interpolation. Both outputs now share a grid covering the
  monitored image's valid footprint, nested in the reference's grid at the reference pixel
  divided by the smallest integer keeping the monitored resolution (3.75 m for PhiSat). Unlike
  the reverted attempt, which covered the whole reference footprint (26267 px square for
  PhiSat), the grid spans the monitored data only (5904 x 6272 px). `karios align` now writes
  that image only: the reference and the alternative ECC candidates are no longer written, and
  the command prints the `gdalwarp` call that resamples the reference onto the output grid for
  `karios process`.
- **`karios align` keeps the monitored image's CRS**: the aligned monitored image was written in
  the reference's CRS, so a WGS 84 scene aligned on a Sentinel-2 tile came out in UTM. It now
  keeps its own CRS and grid: same pixel size and pixel edges, over its corrected footprint, so a
  correction of whole pixels only moves the georeferencing. A rotated or mirrored grid becomes
  north-up in the same CRS, at the same pixel area. Without georeferencing on both images, there
  is no CRS to bring the correction back to, and the output stays on a grid nested in the
  reference's, in its CRS. The printed `gdalwarp` call now gives the target CRS (`-t_srs`) and
  the exact pixel size (`-tr` instead of `-ts`): from a size, gdalwarp divided the extent into a
  pixel size a few ulps off in degrees, and `karios process` refused the two grids.
- **`karios align` handles 10 m references**: OpenCV's brute-force matcher refuses more than
  262143 descriptors, and a PhiSat scene on a 10 m Sentinel-2 crop has 484k; it would also have
  compared all 62k x 484k pairs, about 36 min per direction. Above 10^8 pairs matching now uses a
  FLANN KD-tree, approximate but absorbed by the Lowe ratio and cross-check filters.
- **`karios align` rounds interpolated integer pixels**: the monitored image was warped in
  float32 then cast to its integer type, which truncates: every pixel lost 0.5 DN on average
  (0.37 DN measured on a smooth image shifted by half a pixel). Values are now rounded and
  clipped to the type's range.
- **Tiled SIFT keeps only each tile's strongest keypoints**: every tile computed the descriptors
  of all its keypoints, 550k on a 10 m reference crop, for the 10000 strongest of the image to
  be kept. A keypoint among the image's strongest is among its tile's, so tiles are now capped
  at the same count before computing descriptors: the same keypoints and descriptors, sorted in
  a tile-independent order, for half the SIFT time.
- **`karios align` refines only the best starting point to convergence**: ECC ran its 200
  iterations from every starting point (RANSAC, prior, translation search), and the ones that
  lose ran them without converging, 51-69% of a 10 m PhiSat alignment. Every start now gets a
  25-iteration probe; the probes are compared by gradient correlation and only the winner is
  refined further.
- **`karios align` widens its search window when the georeferencing is further off**: matching
  only searched the reference around the monitored footprint, half its size wider on each side,
  so a larger georeferencing error gave a wrong result silently. A result with no plausible
  estimate, a gradient correlation under 0.2, or a shift beyond 75% of the margin now doubles the
  margin, up to the whole reference, keeping the best result of the windows tried; doubts left
  with the whole reference searched are logged. Only the window is read from the reference file.
- **`karios align` peak memory down from 7.2 to 2.1 GB** on a PhiSat scene and a 10 m
  Sentinel-2 tile, and 3 min 40 s instead of 6 min 20 s. OpenCV's SIFT doubles its input
  before building the pyramid, about 200 bytes per pixel: 6 GB for the 28 Mpx reference crop.
  Images wider than 2048 px are now detected by tiles read with a 128 px margin, keeping each
  tile's core keypoints; the thresholds being absolute, 99.98% of the keypoints lie within
  0.01 px of the whole image's. The reference is also stretched and equalized on its crop only,
  instead of the whole 120 Mpx tile.
- **ECC refinement in `karios align` corrected the wrong way**: ECC's warp maps the reference
  onto the pre-warped monitored image, and was composed without inverting it, so every
  refinement doubled its starting error instead of removing it (a start 2.5 px off ended 5 px
  off on the other side). Its mask also reached the edge of the data, where the gradients see
  the jump to the zero fill; eroding it raises the correlation of identical images from 0.77 to
  0.999. ECC now also works on the reference around the monitored footprint only, 8x faster on
  a footprint a quarter of the crop.
- **`karios align` uses the georeferencing whatever the CRS and grid orientation**: the prior was
  only built for two north-up images in the same CRS, so a PhiSat scene in WGS 84 on a rotated,
  mirrored grid ran blind on a UTM Sentinel-2 tile, matching the whole images for 6 RANSAC inliers
  of 841. The prior is now fitted on a grid of monitored pixels reprojected into the reference's
  pixels (within 0.9 px over that 22 km scene), and the monitored image is straightened by it
  into the reference's orientation before matching, as SIFT does not handle mirrored images.
- **Images in a geographic CRS or on a rotated grid no longer crash `karios process`**: the first
  geotransform term was taken as the pixel size in meters, so a PhiSat scene in WGS 84 on a
  rotated grid got -5.6e-05 "m", which inverted the circular error histogram range. A metric
  pixel size is now only read from a projected CRS on a north-up grid; other images are
  measured in pixels, unless `--input-pixel-size` is given. Their EPSG code is read too (it only
  was for projected CRS), so the key point GeoJSON is written, and the raster products copy the
  reference's full geotransform instead of dropping its rotation terms.
- **Laplacian output no longer clips to near-binary**: `cv2.Laplacian`'s 8 bit output was clipped,
  and `laplacian_to_uint8` discarded sparse edges on flat tiles; one stray pixel could also break
  the matching of float inputs. `--laplacian-power` restores the near-binary behaviour on request.
- **Plots and report**: the overview plot no longer crashes on a perfect match, `$` in names is
  drawn as text instead of mathtext, the mean dx/dy by column plot is corrected, `"auto"` pixel
  size is displayed with its unit.
- **`output_directory` is coerced to `Path`** in `RuntimeConfiguration`.
- **Chips beyond the right or bottom image boundary are skipped**, and the boundary check of the
  ZNCC/NMI chips is no longer off by one.
- **DEM plots no longer crash on matplotlib 3.8**: the shift-by-altitude plot passed `label` to
  `boxplot()`, which only accepts it from matplotlib 3.9, so every run with a DEM failed while
  generating reports.
- **`--no-value` now reaches the matching mask**: it previously only removed surviving key
  points and tinted the overview plot, so a product declaring no-data `0` while actually filled
  with another DN had features detected throughout the fill and reported an inflated valid-pixel
  count (99.93% where the true overlap was 66.63%). The values are now excluded from the KLT
  mask and from the valid-pixel statistic.
- **Key points are no longer lost at tile seams**: tiles did not overlap, so the matching window
  lacked support at every internal boundary. Tiles now read a margin of real neighbouring
  pixels, sized from the pyramid depth. Synthetic padding was measured and rejected: reflected
  or replicated content does not move consistently between the two images, so a window
  overlapping it scores worse than a truncated one.

- **`karios align` subcommand**: standalone command that aligns the monitored image on the reference and writes it in its own CRS and grid, keeping its resolution.
- **Configurable SIFT keypoint limit** (`karios align --sift-nfeatures`, `10000` by default, `0` = unlimited): keeps only the N strongest SIFT keypoints per image, to bound the brute-force matching time and memory on large images.

### Improvements

- **Global alignment algorithm overhaul**: replaced the original rotated-template sweep (±15° rotation, ±128 px translation search via `cv2.matchTemplate`) with a SIFT + homography RANSAC + ECC pipeline. The new algorithm:
  - estimates a full 3×3 homography (8 DOF — translation, rotation, scale, shear, perspective) instead of a 4-DOF rotation+translation+uniform-scale fit;
  - is far more robust on cross-sensor pairs thanks to CLAHE preprocessing, SIFT descriptors, Lowe ratio + mutual cross-check, and ECC refinement on Sobel gradient magnitudes (sensor-invariant);
  - drops the equal-size input constraint;
  - renders the warped monitored image onto the reference's pixel grid so both outputs share a geotransform.
- **Python 3.9+ is genuinely supported**, and a CI job checks the syntax floor with `vermin`.
- **Faster runs**: `scipy.stats` and `skimage` are imported where used (quicker CLI start), the key
  point GeoJSON is built column by column, integer images are equalized by histogram once for the
  mosaic and the overlay, and the report banner is re-encoded as WebP.
- **Less log noise**: per-point and debug-leftover messages are gone.
- **The processing configuration is copied to the output directory before the run**, so it is kept
  when the run fails.
- **Rasterized and combined masks are written with the outputs.**
- **Overview plots use adaptive contrast**, and apply the mask and `--no-value`.
- Codebase reformatted with black 26.3.1.

## 2.1.1 [20260218]

### Fix

- **Correct axis label (TIGI-131)** - Fix axis labeling issue
- **Handle zero standard deviation in ZNCC computation** - Return NaN instead of raising exception when standard deviation is zero
- **Try to better handle some processing errors** - Improve error handling in processing pipeline
- **Update deps** - General dependency updates

## CI/CD

- **Add unit tests for KLT matcher, LargeOffsetMatcher, and ZNCC service** - Extensive unit test coverage for matcher components
- **Add e2e test**
- **Create GitHub Actions workflows for Ubuntu and Windows64** - Add CI support for both platforms
  - Test conda installation and run tests.

## 2.1.0 [20250812]

### New features

- Add generation of chip images of a selection of relevant KP using options `--generate-kp-chips`
- Add ZNCC score (`zncc_score`) for relevant KP in csv and JSON output.

### Fix

- Warning message during plot generation
- Missing conda env update instruction

## 2.0.0 [20240620]

### breaking changes

- DEM and mask files are now arguments, not options

### New features

- Installation: KARIOS can now be used outside of its directory by following installation procedure.
- Create API to use in another application
- Add shift by altitude groups plot
- Add KP geojson output
- Large shift detection (Experimental, know issue: use 11Go with 2 S2 at 10m resolution as reference and monitored image)

### Improvements

- Use [rich-click](https://ewels.github.io/rich-click/) in place of argparse
- Add processing config to output directory
- Add disclaimer in Geometric Error distribution figure about planimetric accuracy.
- Add input images geo information verification
- Refactor configuration by separating processing and plot configuration
- Attempt to better manage memory for large dataset

### Fix

- Fix northing reverse in statistics calculations and statistics usages in error distribution plot.
- Module name appears twice in log

### Documentation

- Add notice in Readme about CE90 accuracy.
- Update input images content recommendation

## 1.0.0 [20240119]

Initial version
