(config)=

# Influence of settings

This section presents the parameters that can be found and modified on the processing configuration JSON file that can be added in the command line input (--conf). Otherwise, a default configuration file will be applied. These parameters are critical for the KLT matching and can greatly change the outputs.

Each parameter comes with an example: KARIOS run on the same pair, a Landsat-8 B4 image
(monitored) against a Sentinel-2 B04 image resampled to 30 m (reference), 3660 x 3660 pixels over
La Crau (France), changing only that parameter in the default configuration. The key point maps
show the matched key points over the monitored image, colored by radial error with the same scale
for all maps; their titles give the number of matched key points, the CE90 and the processing
time. These figures depend on the images: use them to see the direction of the effect of a
parameter, not as values to expect on other data.

## 1. KLT parameters

### 1.1 minDistance

Minimum Euclidean distance (in pixels) between detected feature points (corners).

With small values, features can be very close to each other which implies more corners, especially in textured areas. There could be a risk of redundancy and more similar points (can be good for dense matching, but heavier to track).

For larger values, features are more spread out. There will be fewer points, more spatially uniform coverage, which is good enough for global alignment and computational time, but less interesting for very fine local deformation.

**Example.** From 10 (default) to 30 pixels, the detected corners drop from 20,000, the
`maxCorners` limit, to 6,936 and the matched key points from 13,743 to 3,892, with a sparser
but still even coverage, for a similar CE90. Down to 5 pixels, the corners stay limited to
20,000 by `maxCorners`: only a few more of them get matched (14,794).

![minDistance examples](setting_minDistance.png)

### 1.2 blocksize

Size of the neighborhood (in pixels) used for computing the covariance matrix for corner detection.

With small values, the model will be sensitive to very fine details and noise which is good for high‑resolution, sharp imagery.

For larger values, corners are more stable and less noisy, but it might miss very small features.

**Example.** On these 30 m images, a larger neighborhood (31) matches more key points (14,507)
than the default 15 (13,743) and a smaller one (5) fewer (12,110); the CE90 hardly changes.

![blocksize examples](setting_blocksize.png)

### 1.3 maxCorners

Maximum number of corners (features) to detect.

Can be used to reduce the number of detected points for dense areas when computational power / processing time is an issue.

The limit applies to each tile (see [tile_size](#17-tile_size)), not to the whole image.

**Example.** 1,000 and 5,000 corners give 782 and 3,757 matched key points, against 13,743 with
the default 20,000, for 7 s and 8 s instead of 12 s. The statistics stay close (CE90 26.3 m,
27.1 m and 27.7 m): a few thousand points are enough for a global accuracy figure, many more
are needed to map local deformations.

![maxCorners examples](setting_maxCorners.png)

### 1.4 matching_winsize

Size of the search window (in pixels) used when matching/tracking features between images.

With small windows, the process will be faster and precise when images are already quite aligned. But it might fail if displacement is too large.

For larger windows, the model will be able to handle large displacements between images, making it more robust when initial alignment is rough. But it gets more computationally expensive and can increase risk of mismatches if texture is repetitive.

**Example.** Here, between two different sensors, the 11 pixels window loses half of the matches
(6,710 key points, CE90 32.5 m), while the 51 pixels window matches more key points (17,578) with
a lower CE90 (25.1 m) than the default 25 pixels, for the same processing time.

![matching_winsize examples](setting_matching_winsize.png)

### 1.5 qualityLevel

Threshold for selecting strong corners, expressed as a fraction of the best corner response (between 0 and 1).

With high values, only very strong corners are kept which provides fewer but more reliable features.

With low values, there will be many more corners, including weak ones which could be provide noisy but denser outputs.

**Example.** `qualityLevel` only matters when fewer corners than `maxCorners` pass its
threshold. With the default `maxCorners` (20,000), 0.01, 0.1 and 0.3 give exactly the same
results here: the 20,000 strongest corners all pass the threshold anyway. The maps below are
made with `maxCorners` raised to 200,000: 0.01 and 0.1 still detect about the same number of
corners (50,601 and 50,544), limited by `minDistance`, while 0.6 keeps 35,235 of them: the
removed corners are mostly in poorly textured areas, such as the sea and the plain in the
south-west.

![qualityLevel examples](setting_qualityLevel.png)

### 1.6 xStart

Horizontal offset (in pixels) from which to start processing in the image.

The image is processed by columns of tiles (see [tile_size](#17-tile_size)), and the columns
starting before `xStart` are skipped: the offset is rounded up to a multiple of `tile_size`.
With the default `tile_size` (20,000), larger than most images, any `xStart` above 0 skips the
whole image.

**Example.** With 1,000 pixels tiles, `xStart` 2,000 skips the first two columns of tiles: no
key point is matched left of x = 2,000.

![xStart examples](setting_xStart.png)

### 1.7 tile_size

Size (in pixels) of the processing tile, usually in width/height.

Large images can be too big to process fully, so this allows to process the image in (tile_size) x (tile_size pixel) chunks. Feature detection and matching are done per tile, which reduces memory usage and can parallelize processing.

Smaller tiles means less memory, but more edge effects and overhead.
Larger tiles means better global context, but heavier on RAM.

**Example.** As `maxCorners` applies to each tile, smaller tiles detect more corners in total:
500 and 1,000 pixels tiles match 29,228 and 28,940 key points, against 13,743 with a single
20,000 pixels tile. The extra points also land in poorly textured areas, such as the sea at the
bottom, where most of them are wrong (yellow).

![tile_size examples](setting_tile_size.png)

### 1.8 laplacian_kernel_size

Kernel size for the Laplacian filter.

Used for edge enhancement, focus/texture measure and pre‑filtering before feature detection.

Smaller kernel will make the model more sensitive to fine edges and noise, whereas large kernels will give
a smoother response and emphasize broader structures, better for high resolution imagery.

**Example.** On these 30 m images, the small kernel (3) matches more key points (15,674) with a
lower CE90 (25.3 m) than the default 7 (13,743, 27.7 m), and the large kernel (15) fewer
(9,588, 30.4 m).

![laplacian_kernel_size examples](setting_laplacian_kernel_size.png)

### 1.9 outliers_filtering

Whether to filter out mismatched or inconsistent feature matches after KLT tracking.

When true, bad matches (e.g. due to occlusions, parallax, moving objects, repetitive patterns) are removed.
When false, all matches are kept, including bad matches, which can be risky for the model.

The filter iteratively removes the key points whose displacement is more than 3 standard
deviations, or more than 20 pixels, away from the mean displacement.

**Example.** The filter removes 672 of the 13,743 matched key points: all the outliers, up to
about 250 m away, which set the axes of the circular error plot. The CE90 goes from 27.7 m to
27.1 m.

![outliers_filtering examples](setting_outliers_filtering.png)

## Accuracy analysis

confidence_threshold : parameter that controls the points which are used for the circular error plot and stats.

A higher value will provide more relevant points with a high confidence value, which can lead to more precise statistics but visually less smooth with fewer points.

A lower value will take a lot of points in consideration which can include less relevant results but with nicer display.

This value does not impact the tracking.

**Example.** The matching gives 13,743 key points for the three values below. The statistics
use all of them with 0.0 (CE90 28.2 m), 10,084 with the default 0.4 (CE90 27.7 m) and 2,909
with 0.8 (CE90 26.9 m): a higher threshold removes most outliers from the circular error plot.

![confidence_threshold examples](setting_confidence_threshold.png)

zncc_threshold : minimum ZNCC (zero-mean normalized cross-correlation) of a key point's patches
in both images for its displacement to be used in the circular error plot and stats, on top of
`confidence_threshold`. `null` (default) applies no ZNCC selection.

The KLT score tells how well the tracker converged; the ZNCC tells whether the two patches at
the tracked position look alike. A displacement measured between patches that do not match is
not a measure of the misregistration: leaving these key points out gives the precision (RMSE,
CE90) of the displacements the images confirm. Key points without a ZNCC (constant patch) are
left out too. ZNCC is not computed when a large shift was applied: the statistics then use
`confidence_threshold` only, with a warning.

This value does not impact the tracking.

**Example.** Of the 10,084 key points above the default `confidence_threshold`, 8,504 have a
ZNCC of at least 0.6 and 3,216 of at least 0.8. With 0.6 the standard deviation drops from
0.22 / 0.25 pixel to 0.15 / 0.18 pixel (x / y) and CE90 from 27.7 m to 27.1 m: the farthest
outliers are gone, up to 250 m away with the default against 70 m. 0.8 changes little more
here while keeping a third of the key points.

![zncc_threshold examples](setting_zncc_threshold.png)

(ce-levels)=

### Circular error levels

ce_levels : circular error levels, in percent, computed and reported. CE<sub>p</sub> is the
radius of the circle, centered on a null displacement, that holds p % of the displacements of
the key points the statistics use (after `confidence_threshold` and `zncc_threshold`). It is in
meters, or in pixels when the image resolution is unknown. The default `[90, 95]` gives CE90 and
CE95. Each level is a number strictly between 0 and 100; the levels are sorted and duplicates
removed when the configuration is loaded.

Each level gets:

- a `ce<p>` key in the `statistics` of `summary.json` (`ce99.7` for 99.7); `ce90` and `ce95` are
  always there, whatever the levels, for the tools that read them;
- a line in the console summary and a row in the HTML report;
- in the circular error plot, a circle on the scatter plot, a marker of the same color on the
  radial error curve, and a line in the statistics text.

This value does not impact the tracking, nor which key points the statistics use.

Set the levels in the configuration file:

```json
"accuracy_analysis": {
  "confidence_threshold": 0.4,
  "zncc_threshold": null,
  "ce_levels": [90, 95, 99.7]
}
```

or for one run, on the command line, which overrides the configuration file. The copy of the
configuration written in the output directory holds the levels that ran:

```bash
karios process monitored.tif reference.tif --ce-levels 90,95,99.7
```

`summary.json` then has:

```json
"statistics": {
  "num_points": 10084,
  "mean_x": -0.4228,
  "mean_y": -0.5485,
  "std_x": 0.2221,
  "std_y": 0.2484,
  "ce90": 27.6673,
  "ce95": 30.1174,
  "ce99.7": 50.0485
}
```

**Example.** With the default configuration and `ce_levels` set to `[90, 95, 99.7]`, the 10,084
key points give a CE90 of 27.7 m, a CE95 of 30.1 m and a CE99.7 of 50.0 m. The radial error curve
rises steeply over its last percent: CE99.7 depends on the 30 farthest key points, whereas CE90
and CE95 hardly move with a few outliers. With `zncc_threshold` set to 0.6, which leaves out most
outliers (see above), CE99.7 drops to 37.9 m while CE90 only goes from 27.7 m to 27.1 m. A high
level such as 99.7 is a check on the outliers more than on the bulk of the misregistration.

![Circular error plot with ce_levels 90, 95 and 99.7](setting_ce_levels.png)

(plot-value-ranges)=

## Plot value ranges

By default the plots scale themselves on the data: the radial error colorbar goes from 0 to
`mean + 3 * std` (with `shift_auto_axes_limit`), the angle error colorbar covers the full
-180° / 180° circle, and the circular error scatter axes are symmetric around 0 and reach the
largest displacement. A few outliers or a displacement concentrated in one direction then
squeeze most key points into a narrow part of the color scale or of the scatter plot.

The following optional parameters fix these ranges. Leave them to `null` (or out of the file)
to keep the automatic behavior.

```json
"plot_configuration": {
  "overview": {
    "shift_vmin": 0.4,
    "shift_vmax": 1.2,
    "theta_vmin": 90,
    "theta_vmax": 180
  },
  "ce": {
    "ce_scatter_limit": 100
  }
}
```

A minimum that is not lower than its maximum, or a limit that is not positive, is rejected when the configuration is loaded.

The examples below compare a Landsat-8 B4 image (monitored) with a Sentinel-2 B04 image
resampled to 30 m (reference), processed with the default configuration (left) and the values
above (right).

### Overview: radial and angle error

`shift_vmin` / `shift_vmax` set the radial error colorbar, in pixels, and take precedence over
`shift_auto_axes_limit` / `shift_axes_limit`. `theta_vmin` / `theta_vmax` set the angle error
colorbar, in degrees.

Here 90 % of the key points have a radial error between 0.45 and 1.03 pixel and an angle between
100° and 153°. On the default scales they all get nearly the same shade. With the radial error
range set to 0.4 - 1.2 pixel and the angle range to 90° - 180°, the spatial pattern of the
displacement shows: the radial error is larger in the east of the scene, and the angle goes
from about 110° in the north-west to 140° - 160° in the south-east.
Values out of the range take the color of the nearest bound.

![Overview plot with default and configured value ranges](overview_value_ranges.png)

### Circular error plot

`ce_scatter_limit` sets both axes of the circular error scatter plot, which span
`-ce_scatter_limit` to `ce_scatter_limit` so that the plot stays centered on a null
displacement. The unit is meters (pixels when the image resolution is unknown). The displacement histograms above and to the
right of the scatter share its axes and follow the same range.

Here a few outliers, up to about 250 m away, set the default axes: the bulk of the key points and
the 27.7 m CE90 circle fill only a small part of the plot. Limiting the axes to ±100 m
leaves the farthest outliers out of the view and shows the distribution of the key points around
the mean displacement (-12.7 m easting, -16.5 m northing) and its position against the CE90
circle. Statistics and the circular errors of `ce_levels` ({ref}`ce-levels`)
are computed on all key points whatever the range.

![Circular error plot with default and configured axes limits](ce_value_ranges.png)

```{include} ../_includes/endnote.md
```
