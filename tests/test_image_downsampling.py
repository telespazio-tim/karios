#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the block reduction of a finer reference onto the monitored grid."""

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from osgeo import gdal, osr

import karios
from karios.api import KariosAPI, RuntimeConfiguration
from karios.cli import commands
from karios.core.configuration import (
    ImageDownsamplingConfiguration,
    ProcessingConfiguration,
)
from karios.core.errors import KariosException
from karios.core.image import GdalRasterImage
from karios.core.image_downsampling import (
    block_reduce_mean,
    reduce_reference,
    reference_reduction,
)

gdal.UseExceptions()


def _raster(path, array, origin=(600000.0, 4900020.0), pixel=10.0, epsg=32631, nodata=None):
    """Write `array` as a north-up GeoTIFF and open it as a GdalRasterImage."""
    gdal_type = {np.dtype(np.uint16): gdal.GDT_UInt16, np.dtype(np.float32): gdal.GDT_Float32}
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(path), array.shape[1], array.shape[0], 1, gdal_type[array.dtype]
    )
    dataset.SetGeoTransform((origin[0], pixel, 0, origin[1], 0, -pixel))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    dataset.SetProjection(srs.ExportToWkt())
    band = dataset.GetRasterBand(1)
    band.WriteArray(array)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    dataset.FlushCache()
    band = dataset = None
    return GdalRasterImage(str(path))


@pytest.fixture(name="pair")
def _pair(tmp_path):
    """A 10 m 12 x 12 reference and a 30 m 3 x 3 monitored image starting 1 pixel (30 m) in."""
    reference = _raster(tmp_path / "ref.tif", np.arange(144, dtype=np.uint16).reshape(12, 12))
    monitored = _raster(
        tmp_path / "mon.tif",
        np.zeros((3, 3), dtype=np.uint16),
        origin=(600030.0, 4899990.0),
        pixel=30.0,
    )
    return reference, monitored


def test_block_reduce_mean_rounds_like_sen2like_and_keeps_the_type():
    array = np.array([[1, 2], [2, 2]], dtype=np.uint16)  # mean 1.75
    reduced = block_reduce_mean(array, 2)
    assert reduced.dtype == np.uint16
    assert reduced.tolist() == [[2]]
    # sen2like / sen2cor: np.uint16(mean + 0.5), so 1.5 rounds up
    assert block_reduce_mean(np.array([[1, 2], [1, 2]], dtype=np.uint16), 2).tolist() == [[2]]


def test_block_reduce_mean_keeps_floats():
    reduced = block_reduce_mean(np.array([[1, 2], [2, 2]], dtype=np.float32), 2)
    assert reduced.dtype == np.float32
    assert reduced.tolist() == [[1.75]]


def test_a_block_holding_no_data_is_no_data():
    array = np.array([[0, 5, 5, 5], [5, 5, 5, 5]], dtype=np.uint16)
    assert block_reduce_mean(array, 2, nodata=0).tolist() == [[0, 5]]


def test_reduction_applies_to_an_integer_finer_reference_on_the_same_grid(pair):
    reference, monitored = pair
    assert reference_reduction(reference, monitored) == ((3, 3, 3), "")


def test_reduced_reference_is_on_the_monitored_grid(pair, tmp_path):
    reference, monitored = pair
    reduced, reason = reduce_reference(reference, monitored, tmp_path / "out")

    assert reason == ""
    assert reduced.is_compatible_with(monitored)
    assert reduced.array.dtype == np.uint16
    full = reference.array.astype(float)
    expected = np.floor(full[3:12, 3:12].reshape(3, 3, 3, 3).mean(axis=(1, 3)) + 0.5)
    assert reduced.array.tolist() == expected.tolist()


@pytest.mark.parametrize(
    "monitored_kwargs, reason",
    [
        ({"pixel": 25.0}, "integer multiple"),  # 10 m -> 25 m
        ({"pixel": 10.0}, "integer multiple"),  # same pixel size: no reduction
        ({"origin": (600035.0, 4899990.0)}, "pixel corner"),
        ({"origin": (599970.0, 4899990.0)}, "inside the reference"),
        ({"epsg": 32632}, "same CRS"),
    ],
)
def test_reduction_does_not_apply(tmp_path, monitored_kwargs, reason):
    reference = _raster(tmp_path / "ref.tif", np.zeros((12, 12), dtype=np.uint16))
    kwargs = {"origin": (600030.0, 4899990.0), "pixel": 30.0, **monitored_kwargs}
    monitored = _raster(tmp_path / "mon.tif", np.zeros((3, 3), dtype=np.uint16), **kwargs)

    reduction, why = reference_reduction(reference, monitored)

    assert reduction is None
    assert reason in why


def _api(out_dir, reduce):
    config = ProcessingConfiguration.from_file(
        Path(karios.__file__).parent / "configuration" / "processing_configuration.json"
    )
    config.image_downsampling_configuration.reduce_reference = reduce
    runtime = RuntimeConfiguration(
        output_directory=out_dir,
        pixel_size=None,
        title_prefix=None,
        gen_kp_mask=False,
        gen_delta_raster=False,
        generate_kp_chips=False,
        dem_description=None,
        enable_large_shift_detection=False,
    )
    return KariosAPI(config, runtime)


def test_api_reduces_the_reference_when_enabled(pair, tmp_path):
    reference, monitored = pair
    api = _api(tmp_path / "out", reduce=True)
    # pylint: disable-next=protected-access
    loaded_reference, _ = api._load_images(reference.filepath, monitored.filepath)
    assert loaded_reference.file_name == "reduced_x3_ref.tif"
    assert loaded_reference.is_compatible_with(monitored)


def test_api_suggests_the_option_when_disabled(pair, tmp_path):
    reference, monitored = pair
    api = _api(tmp_path / "out", reduce=False)
    with pytest.raises(KariosException, match="reduce_reference to true"):
        api._load_images(reference.filepath, monitored.filepath)  # pylint: disable=protected-access


def test_reference_reduction_is_on_by_default():
    config = ProcessingConfiguration.from_file(
        Path(karios.__file__).parent / "configuration" / "processing_configuration.json"
    )
    assert config.image_downsampling_configuration.reduce_reference is True
    # Configuration files written before the option get it too
    assert ImageDownsamplingConfiguration().reduce_reference is True


def test_cli_option_bypasses_the_reference_reduction(pair, tmp_path, caplog):
    reference, monitored = pair
    result = CliRunner().invoke(
        commands.cli,
        [
            "process",
            monitored.filepath,
            reference.filepath,
            "--out",
            str(tmp_path / "out"),
            "--no-reference-reduction",
            "--no-log-file",
        ],
    )
    assert result.exit_code != 0
    assert "remove the --no-reference-reduction option" in caplog.text + result.output
    assert not list((tmp_path / "out").rglob("reduced_x3_*.tif"))
