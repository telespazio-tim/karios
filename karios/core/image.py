# -*- coding: utf-8 -*-
# Copyright (c) 2026 Telespazio France.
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


"""Module for image classes."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterator

import numpy as np
from numpy.typing import NDArray
from osgeo import gdal, osr

logger = logging.getLogger(__name__)


class GdalError(Exception):
    """
    Custom exception for GDAL-related errors.

    This exception is raised when GDAL operations fail, providing more
    specific error information than generic exceptions.
    """


# Drivers that read pixels or features from other files or the network on the
# dataset's behalf. A ".tif" that is really a VRT can map any local file into
# pixels (raw raster bands) or make requests (remote sources); inputs are
# expected to hold their own data. Convert such datasets with gdal_translate or
# ogr2ogr first.
REFUSED_RASTER_DRIVERS = frozenset(
    {
        "VRT",
        "GTI",
        "DERIVED",
        "WMS",
        "WMTS",
        "WCS",
        "HTTP",
        "EEDAI",
        "DAAS",
        "PLMOSAIC",
        "OGCAPI",
        "STACIT",
        "STACTA",
    }
)
REFUSED_VECTOR_DRIVERS = frozenset(
    {
        "OGR_VRT",
        "WFS",
        "OAPIF",
        "CSW",
        "Elasticsearch",
        "CouchDB",
        "MongoDBv3",
        "PostgreSQL",
        "MySQL",
        "MSSQLSpatial",
        "OCI",
        "ODBC",
        "NGW",
        "Carto",
        "AmigoCloud",
        "EEDA",
        "PLSCENES",
        "GPSBabel",
    }
)
NETWORK_PATHS = (
    "/vsicurl",
    "/vsis3",
    "/vsigs",
    "/vsiaz",
    "/vsiadls",
    "/vsioss",
    "/vsiswift",
    "/vsihdfs",
    "/vsiwebhdfs",
    "http://",
    "https://",
    "ftp://",
)


def check_dataset_path(path: str, kind: int = gdal.OF_RASTER) -> None:
    """Refuse network paths and drivers that read other data, before opening anything.

    `kind` is gdal.OF_RASTER or gdal.OF_VECTOR. Raises GdalError.
    """
    lowered = str(path).lower()
    if any(prefix in lowered for prefix in NETWORK_PATHS):
        raise GdalError(f"Network paths are not accepted as input: {path}")
    driver = gdal.IdentifyDriverEx(str(path), kind)
    refused = REFUSED_VECTOR_DRIVERS if kind == gdal.OF_VECTOR else REFUSED_RASTER_DRIVERS
    if driver is not None and driver.ShortName in refused:
        raise GdalError(
            f"{path} is a {driver.ShortName} dataset, which reads other files or the network; "
            "convert it to a self-contained file first (gdal_translate or ogr2ogr)"
        )


@contextmanager
def open_gdal_dataset(dataset_path: str) -> Iterator[gdal.Dataset]:
    """
    Context manager for safely opening and closing GDAL datasets.

    This function provides a context manager that ensures proper resource cleanup
    when working with GDAL datasets, even when exceptions occur.

    Args:
        dataset_path (str): Path to the dataset

    Yields:
        gdal.Dataset: Opened GDAL dataset

    Raises:
        GdalError: If the dataset cannot be opened
    """
    check_dataset_path(dataset_path)
    ds = gdal.Open(dataset_path)
    if ds is None:
        raise GdalError(f"Failed to open dataset: {dataset_path}")
    try:
        yield ds
    finally:
        ds = None  # Close dataset to free resources


def shift_image(img: NDArray, y_off=0, x_off=0) -> NDArray:
    """Apply x and y offset to the given image array.
    Keep img shape, fill with zero blank cell

    Args:
        img (NDArray): image array to shift
        y_off (int, optional): y offset to apply. Defaults to 0.
        x_off (int, optional): x offset to apply. Defaults to 0.

    Returns:
        NDArray: shifted img array
    """

    y_off = int(round(y_off))
    x_off = int(round(x_off))
    # simple shift image, at pixel precision
    img_new = np.zeros(img.shape, img.dtype)
    if x_off > 0:
        img_new[:, :-x_off] = img[:, x_off:]
    elif x_off < 0:
        img_new[:, -x_off:] = img[:, :x_off]
    if x_off != 0:
        img = img_new
        img_new = np.zeros(img.shape, img.dtype)
    if y_off > 0:
        img_new[:-y_off, :] = img[y_off:, :]
    elif y_off < 0:
        img_new[-y_off:, :] = img[:y_off, :]
    if y_off != 0:
        img = img_new

    return img


def rasterize_vector_mask(
    vector_path: str,
    reference_image: GdalRasterImage,
    output_path: Optional[str] = None,
) -> GdalRasterImage:
    """Rasterize a vector file to create a mask aligned with the reference image.

    Args:
        vector_path: Path to vector file (GeoJSON, Shapefile, etc.)
        reference_image: Reference GdalRasterImage to align the rasterized mask
        output_path: Optional path to save the rasterized mask. If None, creates a temporary file.

    Returns:
        GdalRasterImage: Rasterized mask aligned with reference image

    Raises:
        GdalError: If vector file cannot be opened or rasterization fails
    """
    import tempfile

    logger.info("Rasterizing vector mask: %s", vector_path)

    # Open vector file
    check_dataset_path(vector_path, gdal.OF_VECTOR)
    vector_ds = gdal.OpenEx(vector_path, gdal.OF_VECTOR)
    if vector_ds is None:
        raise GdalError(f"Failed to open vector file: {vector_path}")

    try:
        # Get vector layer
        layer = vector_ds.GetLayer()
        if layer is None:
            raise GdalError(f"No layer found in vector file: {vector_path}")

        # Create output raster
        driver = gdal.GetDriverByName("GTiff")

        # Create temporary file if no output path provided
        if output_path is None:
            temp_file = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
            output_path = temp_file.name
            temp_file.close()

        # Create raster dataset with same geotransform and projection as reference
        raster_ds = driver.Create(
            output_path,
            reference_image.x_size,
            reference_image.y_size,
            1,
            gdal.GDT_Byte,
        )

        if raster_ds is None:
            raise GdalError(f"Failed to create raster dataset: {output_path}")

        try:
            # Set geotransform and projection from reference image
            raster_ds.SetGeoTransform(reference_image.geo_transform)
            raster_ds.SetProjection(reference_image.projection)

            # Initialize with zeros (background)
            band = raster_ds.GetRasterBand(1)
            band.Fill(0)

            # Rasterize vector features
            # Burn value 1 for features (valid pixels)
            # Use RasterizeLayer instead of Rasterize for better GDAL 3.x compatibility
            gdal.RasterizeLayer(
                raster_ds,
                [1],  # Bands to burn into
                layer,
                options=["BURN=1", "ALL_TOUCHED=TRUE"],
            )

            # Flush cache to ensure data is written
            raster_ds.FlushCache()

            logger.info("Vector mask rasterized successfully: %s", output_path)

            return GdalRasterImage(output_path)

        except Exception as e:
            raster_ds = None
            raise GdalError(f"Error during rasterization: {str(e)}")
        finally:
            raster_ds = None

    finally:
        vector_ds = None


def get_image_resolution(
    mon_img: GdalRasterImage,
    ref_img: GdalRasterImage,
    default_value: float | None = None,
) -> float | None:
    """Get the monitored image resolution.
    - If monitored image is not geo ref, it does not have a "real" pixel size.
        Use 'default_value' if provided, otherwise '1.0'
    - If monitored image have pixel size, and 'default_value' is set,
        ignore default and use monitored pixel size.

    Args:
        mon_img (GdalRasterImage): monitored image
        ref_img (GdalRasterImage): reference image, only for log information
        default_value (float | None, optional):
            Pixel size to consider for images that does not have a "real" pixel size.
            Defaults to None.

    Returns:
        float: the image resolution /pixel size to consider,
        None if no default value and image does not have resolution information.
    """
    if not mon_img.have_pixel_resolution():
        if default_value is None:
            logger.warning(
                # pylint: disable-next=line-too-long
                "No pixel resolution provided by user and resolution cannot be read from image to monitor"
            )
        else:
            logger.info(
                "Input image does not have pixel size information, use provided pixel size %s",
                default_value,
            )
        return default_value

    if mon_img.have_pixel_resolution() and default_value is not None:
        logger.warning(
            # pylint: disable-next=line-too-long
            "User provides pixel resolution but resolution can be read from image to monitor, use input image resolution"
        )

    if abs(mon_img.x_res) != abs(mon_img.y_res):
        logger.warning(
            "Monitored image X pixel size and Y pixel size differ: %s, %s, consider X pixel size",
            mon_img.x_res,
            mon_img.y_res,
        )

    if ref_img.x_res and abs(mon_img.x_res) != abs(ref_img.x_res):
        logger.warning(
            "Monitored and reference images X resolution differ, %s vs %s",
            mon_img.x_res,
            ref_img.x_res,
        )
    if ref_img.x_res is None:
        logger.warning("Unable to get reference image pixel size")

    logger.info("Monitored image pixel size: %s", mon_img.x_res)
    return mon_img.x_res


class GdalRasterImage:
    # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Raster class using gdal to read image."""

    def __init__(self, filename):
        self.filepath = filename
        self.file_name = os.path.basename(self.filepath)
        self._read_header()
        self._array = None

    @property
    def geo_transform(self) -> tuple | None:
        """Provides image gdal geotransform
        see https://gdal.org/en/stable/tutorials/geotransforms_tut.html

        Returns:
            tuple | None: EPSG code, None if no projection
        """
        return self._geo

    @property
    def x_res(self) -> int | float:
        """X resolution

        Returns:
            int | float: image X resolution
        """
        return self._geo[1]

    @property
    def y_res(self) -> int | float:
        """Y resolution

        Returns:
            int | float: image Y resolution, could be negative depending image SRS
        """
        return self._geo[5]

    @property
    def x_min(self) -> int | float:
        """UL pixel X coordinate

        Returns:
            int | float: UL X coordinate in image SRS if any
        """
        return self._geo[0]

    @property
    def y_max(self) -> int | float:
        """UL pixel Y coordinate

        Returns:
            int | float: UL Y coordinate in image SRS if any
        """
        return self._geo[3]

    def _read_header(self):
        # geo information
        with open_gdal_dataset(self.filepath) as dataset:
            self._geo = dataset.GetGeoTransform()
            self.x_size = dataset.RasterXSize
            self.y_size = dataset.RasterYSize

            self.x_max = self.x_min + self.x_size * self.x_res
            self.y_min = self.y_max + self.y_size * self.y_res
            self.projection = dataset.GetProjection()
            self.spatial_ref = dataset.GetSpatialRef()

            band = dataset.GetRasterBand(1)
            self._no_data_value = band.GetNoDataValue()
            band = None

    @property
    def no_data_value(self) -> float | None:
        """No-data sentinel declared by the raster band, or None if unset."""
        return self._no_data_value

    def have_pixel_resolution(self) -> bool:
        """Indicate if the image has a pixel size in its CRS linear unit, usable as meters.

        Only a projected CRS on a north-up grid gives one: in a geographic CRS the
        geotransform steps are degrees, and on a rotated grid they are not the
        pixel sides (a PhiSat scene in WGS 84 has 5.14 m by 4.57 m pixels, 16°
        apart). Such images are measured in pixels, like unreferenced ones,
        unless the user provides a pixel size.

        Returns:
            bool: 'True' if the image have a pixel size.
        """
        if not self.projection or self.spatial_ref is None:
            return False
        north_up = self._geo[2] == 0 and self._geo[4] == 0
        return bool(self.spatial_ref.IsProjected()) and north_up

    def get_epsg(self) -> str | None:
        """Return image EPSG code as

        Returns:
            str|None: EPSG code as "EPSG: XXXX"
        """
        if not self.projection:
            return None
        srs = osr.SpatialReference(wkt=self.projection)
        # PROJCS|AUTHORITY only exists for projected CRS: a WGS 84 image has none
        return srs.GetAuthorityCode(None)

    def read(self, band_id, x_off, y_off, x_size, y_size) -> NDArray:
        # pylint: disable=too-many-arguments
        """Read box of band denoted by 'band_id' at offset.
        This is a combination of gdal dataset 'GetRasterBand' and band 'ReadAsArray' usage.

        Args:
          band_id: band index, starting to 1
          x_off: image X_offset
          y_off: image Y offset
          x_size: X size of the box
          y_size: Y size of the box

        Returns:
          NDArray: extracted box in the image.
        """
        if (
            band_id == 1
            and self._array is not None
            and 0 <= x_off
            and 0 <= y_off
            and 0 < x_size
            and 0 < y_size
            and x_off + x_size <= self.x_size
            and y_off + y_size <= self.y_size
        ):
            # Band 1 is already in memory (`array`): copy the box rather than
            # decode the file again. A copy, as GDAL returns an array of its own.
            # Other windows go to GDAL, which raises on those out of the raster.
            return self._array[y_off : y_off + y_size, x_off : x_off + x_size].copy()

        with open_gdal_dataset(self.filepath) as dataset:
            band = dataset.GetRasterBand(band_id)
            data = band.ReadAsArray(x_off, y_off, x_size, y_size)
            band = None  # Explicitly release the band object
            return data

    @property
    def array(self) -> NDArray:
        """Access to image array

        Returns:
            NDArray: image pixel array
        """
        if self._array is None:

            with open_gdal_dataset(self.filepath) as dataset:
                band = dataset.GetRasterBand(1)
                self._array = band.ReadAsArray()
                band = None  # Explicitly release the band object

        return self._array

    def to_raster(self, file_path: str, data: NDArray | list[NDArray], e_type=gdal.GDT_Byte):
        """Creates a raster file using input image size and res

        Args:
            file_path (str): destination mask file path
            data (NDArray | list(NDArray)): data to write, if is list, one array per band to write
            e_type (int): GDALDataType, see https://gdal.org/doxygen/gdal_8h.html#a22e22ce0a55036a96f652765793fb7a4
        """

        mono_band = not isinstance(data, list)

        nb_band = len(data) if not mono_band else 1

        creation_options = ["COMPRESS=LZW"]
        # for int8
        driver = gdal.GetDriverByName("GTiff")
        dataset = driver.Create(
            file_path,
            xsize=self.x_size,
            ysize=self.y_size,
            bands=nb_band,
            eType=e_type,
            options=creation_options,
        )

        if self.projection:
            dataset.SetProjection(self.projection)

        geo_transform = (self.x_min, self.x_res, 0, self.y_max, 0, self.y_res)
        dataset.SetGeoTransform(geo_transform)

        if mono_band:
            dataset.GetRasterBand(1).WriteArray(data)
        else:
            for band_number, band_array in enumerate(data, 1):
                dataset.GetRasterBand(band_number).WriteArray(band_array)

        dataset.FlushCache()
        dataset = None

    @staticmethod
    def _same_crs(first, second) -> bool:
        """Whether two spatial references are the same CRS.

        IsSame compares the WKT definitions and reports a mismatch for the same
        CRS written differently (e.g. an extra AUTHORITY tag), so equal EPSG
        codes are accepted too. Two references without any code are not.
        """
        if first.IsSame(second):
            return True
        code = first.GetAuthorityCode(None)
        return code is not None and code == second.GetAuthorityCode(None)

    def is_compatible_with(self, image: GdalRasterImage) -> bool:
        """Check that images have same geometric and geographic specifications

        Args:
            image (GdalRasterImage): image to compare with

        Returns:
            bool: True images have same geometric and geographic specifications.
                False (not an exception) when either image has no spatial
                reference at all - e.g. a plain array saved as GeoTIFF without
                ever being geocoded - since there is then nothing to compare.
        """
        if self.spatial_ref is None or image.spatial_ref is None:
            return False
        return (
            self._same_crs(self.spatial_ref, image.spatial_ref)
            and (self._geo == image._geo)
            and (self.x_size == image.x_size)
            and (self.y_size == image.y_size)
        )

    @property
    def image_information(self) -> str:
        """
        Returns:
            str: Images geometric and geographic specifications info
        """
        projection = self.projection or "<none - image has no spatial reference>"
        return f"""Projection: {projection}
        GetGeoTransform: {self._geo}
        X Size: {self.x_size}
        Y Size: {self.y_size}
        """

    def clear_cache(self):
        """Clear the cached array to free memory."""
        if self._array is not None:
            self._array = None
