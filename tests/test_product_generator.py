#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the key point products on a rotated WGS 84 grid."""

import json

import numpy as np
import pandas as pd
from osgeo import gdal, osr

from karios.api.config import RuntimeConfiguration
from karios.core.image import GdalRasterImage
from karios.report.product_generator import ProductGenerator

# PhiSat scene_0_BC_band_0.tiff: WGS 84 degrees on a rotated, skewed grid
PHISAT_WGS84 = (5.0185, -5.63e-05, -1.22e-05, 43.5735, 2.16e-05, -4.04e-05)


def _reference(path, width=64, height=64):
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), width, height, 1, gdal.GDT_UInt16)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    dataset.SetProjection(srs.ExportToWkt())
    dataset.SetGeoTransform(PHISAT_WGS84)
    dataset = None
    return GdalRasterImage(str(path))


def test_products_keep_the_rotated_georeferencing(tmp_path):
    """Rasters copy the full geotransform; the GeoJSON is in the reference's EPSG, rotated."""
    reference = _reference(tmp_path / "ref.tif")
    points = pd.DataFrame(
        {
            "x0": [10.0, 40.0],
            "y0": [20.0, 5.0],
            "dx": [0.1, -0.2],
            "dy": [0.4, 0.5],
            "score": [0.8, 0.9],
            "radial error": [0.41, 0.54],
            "angle": [76.0, 112.0],
            "zncc_score": [0.93, float("nan")],
        }
    )
    config = RuntimeConfiguration(
        output_directory=tmp_path,
        gen_kp_mask=True,
        gen_delta_raster=True,
        generate_kp_chips=False,
        enable_large_shift_detection=False,
    )

    products = ProductGenerator(config, points, reference).generate_products()

    rasters = [p for p in products if p.endswith(".tif")]
    assert len(rasters) == 2
    for raster in rasters:
        assert gdal.Open(raster).GetGeoTransform() == PHISAT_WGS84

    geojson = json.loads((tmp_path / "kp_delta.json").read_text(encoding="utf-8"))
    assert geojson["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::4326"
    lon, lat = geojson["features"][0]["geometry"]["coordinates"]
    assert [lon, lat] == list(gdal.ApplyGeoTransform(PHISAT_WGS84, 10.0, 20.0))
    assert geojson["features"][0]["properties"]["zncc_score"] == 0.93
    assert geojson["features"][1]["properties"]["zncc_score"] is None


def test_kp_raster_holds_each_displacement_at_its_pixel_and_nan_elsewhere(tmp_path):
    """Written by blocks of rows: across block edges, and the last point wins on a shared pixel."""
    reference = _reference(tmp_path / "ref.tif", width=40, height=600)
    rng = np.random.default_rng(0)
    n = 500
    points = pd.DataFrame(
        {
            "x0": rng.uniform(0, 40, n),
            "y0": rng.uniform(0, 600, n),
            "dx": rng.normal(size=n),
            "dy": rng.normal(size=n),
            "score": rng.uniform(size=n),
            "radial error": rng.uniform(size=n),
            "angle": rng.uniform(-180, 180, n),
        }
    )
    points.loc[n - 1, ["x0", "y0"]] = points.loc[0, ["x0", "y0"]].to_numpy() + 0.2  # same pixel
    config = RuntimeConfiguration(
        output_directory=tmp_path,
        gen_kp_mask=False,
        gen_delta_raster=True,
        generate_kp_chips=False,
        enable_large_shift_detection=False,
    )

    ProductGenerator(config, points, reference).generate_products()

    expected = np.full((2, 600, 40), np.nan, dtype=np.float32)
    for x, y, dx, dy in points[["x0", "y0", "dx", "dy"]].itertuples(index=False):
        expected[:, int(y), int(x)] = (dx, dy)  # in order: the last one wins
    written = gdal.Open(str(tmp_path / "kp_delta.tif"))
    assert np.array_equal(written.ReadAsArray(), expected, equal_nan=True)
    assert all(np.isnan(written.GetRasterBand(b).GetNoDataValue()) for b in (1, 2))
