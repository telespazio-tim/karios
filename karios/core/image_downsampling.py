# -*- coding: utf-8 -*-
# Copyright (c) 2025 Telespazio France.
#
# This file is part of KARIOS.
# See https://github.com/telespazio-tim/karios for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Integer-ratio downsampling of GdalRasterImage rasters using block_reduce.

Also reduces a finer reference onto the monitored grid (`reduce_reference`).
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from osgeo import gdal, gdal_array
from skimage.measure import block_reduce

from karios.core.image import GdalRasterImage

logger = logging.getLogger(__name__)


def downsample_raster(
    source: GdalRasterImage,
    ratio: int,
    out_path: Path,
) -> GdalRasterImage:
    """Write a downsampled copy of `source` to `out_path` and return it.

    Uses block_reduce with np.nanmean. Pixels equal to the raster's no-data
    sentinel are replaced with NaN before reduction so they are excluded from
    each block's average; blocks where every sub-pixel was no-data are
    restored to the sentinel afterwards.

    The output raster keeps the source origin; its pixel size is multiplied
    by `ratio`. Trailing zero padding introduced by block_reduce when the
    source dimensions aren't multiples of the ratio is dropped so the output
    is exactly floor(size/ratio) wide and tall.
    """
    if ratio < 1:
        raise ValueError(f"Downsampling ratio must be >= 1, got {ratio}")
    if ratio == 1:
        return source

    arr = source.array.astype(np.float64, copy=False)
    nodata = source.no_data_value
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)

    reduced = block_reduce(arr, block_size=(ratio, ratio), func=np.nanmean)

    if nodata is not None:
        reduced = np.where(np.isnan(reduced), nodata, reduced)

    new_y = source.y_size // ratio
    new_x = source.x_size // ratio
    reduced = reduced[:new_y, :new_x]

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(out_path),
        xsize=new_x,
        ysize=new_y,
        bands=1,
        eType=gdal.GDT_Float32,
        options=["COMPRESS=LZW"],
    )
    if source.projection:
        dataset.SetProjection(source.projection)
    dataset.SetGeoTransform(
        (source.x_min, source.x_res * ratio, 0, source.y_max, 0, source.y_res * ratio)
    )

    band = dataset.GetRasterBand(1)
    band.WriteArray(reduced)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    dataset.FlushCache()
    band = None
    dataset = None

    logger.info(
        "Downsampled %s by %dx: %dx%d -> %dx%d",
        source.file_name,
        ratio,
        source.x_size,
        source.y_size,
        new_x,
        new_y,
    )
    return GdalRasterImage(str(out_path))


# Relative tolerance on pixel sizes and offsets, which geotransforms store as floats
_GRID_TOLERANCE = 1e-6


def _integer_ratio(value: float) -> Optional[int]:
    """`value` as an int when it is one within the grid tolerance, None otherwise."""
    nearest = round(value)
    return int(nearest) if abs(value - nearest) <= _GRID_TOLERANCE * max(1.0, abs(value)) else None


def reference_reduction(
    reference: GdalRasterImage, monitored: GdalRasterImage
) -> tuple[Optional[tuple[int, int, int]], str]:
    """How to block-reduce `reference` exactly onto the grid of `monitored`.

    The reduction is exact, without any resampling, when both images share
    their CRS on north-up grids, the reference pixel is an integer factor R >= 2
    finer than the monitored one along both axes, and the monitored footprint
    starts on a reference pixel corner and lies inside the reference: each
    R x R block of reference pixels is then one monitored pixel.

    Returns:
        ((factor, x_offset, y_offset), "") with the offsets in reference
        pixels of the monitored footprint, or (None, reason) when the
        reduction does not apply.
    """
    # pylint: disable=too-many-return-statements
    if reference.spatial_ref is None or monitored.spatial_ref is None:
        return None, "an image has no spatial reference"
    # pylint: disable-next=protected-access
    if not GdalRasterImage._same_crs(reference.spatial_ref, monitored.spatial_ref):
        return None, "the images are not in the same CRS"
    for image in (reference, monitored):
        if image.geo_transform[2] != 0 or image.geo_transform[4] != 0:
            return None, f"{image.file_name} is not on a north-up grid"

    factor_x = _integer_ratio(monitored.x_res / reference.x_res)
    factor_y = _integer_ratio(monitored.y_res / reference.y_res)
    if factor_x is None or factor_y is None or factor_x != factor_y or factor_x < 2:
        return None, (
            f"the monitored pixel size ({monitored.x_res:g} x {abs(monitored.y_res):g}) is not "
            f"the same integer multiple, at least 2, of the reference one "
            f"({reference.x_res:g} x {abs(reference.y_res):g}) along both axes"
        )
    factor = factor_x

    x_offset = _integer_ratio((monitored.x_min - reference.x_min) / reference.x_res)
    y_offset = _integer_ratio((monitored.y_max - reference.y_max) / reference.y_res)
    if x_offset is None or y_offset is None:
        return None, "the monitored grid does not start on a reference pixel corner"
    if (
        x_offset < 0
        or y_offset < 0
        or x_offset + monitored.x_size * factor > reference.x_size
        or y_offset + monitored.y_size * factor > reference.y_size
    ):
        return None, "the monitored footprint is not inside the reference image"
    return (factor, x_offset, y_offset), ""


def block_reduce_mean(array: NDArray, factor: int, nodata: Optional[float] = None) -> NDArray:
    """Average each `factor` x `factor` block, as sen2like reduces Sentinel-2 10 m to 30 m.

    sen2like (grids/mgrs_framing.py) and sen2cor use
    `np.uint16(block_reduce(array, (R, R), np.mean) + 0.5)`: the block mean,
    rounded to the nearest integer for an integer image, which keeps its type.
    A block holding a no-data pixel is no data: averaging the sentinel in would
    make a value the sensor never measured.

    The array dimensions must be multiples of `factor`.
    """
    reduced = block_reduce(array, block_size=(factor, factor), func=np.mean)
    if np.issubdtype(array.dtype, np.integer):
        reduced = np.floor(reduced + 0.5).astype(array.dtype)
    else:
        reduced = reduced.astype(array.dtype)
    if nodata is not None:
        has_nodata = block_reduce(array == nodata, block_size=(factor, factor), func=np.max)
        reduced[has_nodata] = nodata
    return reduced


def reduce_reference(
    reference: GdalRasterImage, monitored: GdalRasterImage, out_dir: Path
) -> tuple[Optional[GdalRasterImage], str]:
    """Block-reduce `reference` onto the grid of `monitored`, when that is exact.

    See `reference_reduction` for when it applies, and `block_reduce_mean` for
    the reduction. The reduced reference is written to `out_dir` as a GeoTIFF
    of the reference data type, on the monitored grid.

    Returns:
        (reduced reference, "") or (None, reason it does not apply)
    """
    reduction, reason = reference_reduction(reference, monitored)
    if reduction is None:
        return None, reason
    factor, x_offset, y_offset = reduction

    window = reference.read(
        1, x_offset, y_offset, monitored.x_size * factor, monitored.y_size * factor
    )
    reduced = block_reduce_mean(window, factor, reference.no_data_value)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"reduced_x{factor}_{Path(reference.file_name).stem}.tif"
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(out_path),
        xsize=monitored.x_size,
        ysize=monitored.y_size,
        bands=1,
        eType=gdal_array.NumericTypeCodeToGDALTypeCode(reduced.dtype),
        options=["COMPRESS=LZW"],
    )
    dataset.SetProjection(reference.projection)
    dataset.SetGeoTransform(monitored.geo_transform)
    band = dataset.GetRasterBand(1)
    band.WriteArray(reduced)
    if reference.no_data_value is not None:
        band.SetNoDataValue(reference.no_data_value)
    dataset.FlushCache()
    band = None
    dataset = None

    logger.info(
        "Reference %s block-reduced by %dx onto the monitored grid: %s",
        reference.file_name,
        factor,
        out_path,
    )
    return GdalRasterImage(str(out_path)), ""
