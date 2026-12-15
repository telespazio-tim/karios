#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the --ce-levels option of karios process."""

import json
from types import SimpleNamespace

import pytest
import rich_click as click
from click.testing import CliRunner

from karios.cli import commands


@pytest.mark.parametrize(
    "value, levels",
    [
        ("90,95,99.7", [90.0, 95.0, 99.7]),
        (" 99.7 , 90 ", [90.0, 99.7]),
        ("50", [50.0]),
        ("90,90,95,", [90.0, 95.0]),
    ],
)
def test_ce_levels_callback_parses_levels(value, levels):
    assert commands.ce_levels_callback(None, None, value) == levels


def test_ce_levels_callback_without_option_keeps_the_configuration():
    assert commands.ce_levels_callback(None, None, None) is None


@pytest.mark.parametrize("value", ["abc", "0", "100", "-5", "90,101", "", ",", "nan"])
def test_ce_levels_callback_rejects_invalid_levels(value):
    with pytest.raises(click.BadParameter, match="percentages between 0 and 100"):
        commands.ce_levels_callback(None, None, value)


class _FakeApi:
    """KariosAPI stand-in: reports the circular error at each configured level."""

    configuration = None

    def __init__(self, processing_configuration, runtime_configuration):
        _FakeApi.configuration = processing_configuration
        self._out = runtime_configuration.output_directory

    def process(self, *_args):
        levels = self.configuration.accuracy_analysis_configuration.ce_levels
        ce = {level: level / 10 for level in levels}
        accuracy = SimpleNamespace(
            valid_pixels=10,
            total_pixels=20,
            mean_x=0.1,
            mean_y=0.2,
            std_x=0.3,
            std_y=0.4,
            ce90=9.0,
            ce95=9.5,
            ce=ce,
            quality=None,
            summary_file=None,
        )
        reports = SimpleNamespace(
            overview_plot="01.png",
            dx_plot="02.png",
            dy_plot="03.png",
            ce_plot="04.png",
            mosaic=None,
            overlay=None,
            html_report=None,
            dem_plots=[],
            products=[],
            coverage_plot=None,
        )
        return SimpleNamespace(points=[1, 2, 3]), accuracy, reports


def _process(tmp_path, monkeypatch, *options):
    monkeypatch.setattr(commands, "KariosAPI", _FakeApi)
    for name in ("mon.tif", "ref.tif"):
        (tmp_path / name).touch()
    result = CliRunner().invoke(
        commands.cli,
        [
            "process",
            str(tmp_path / "mon.tif"),
            str(tmp_path / "ref.tif"),
            "--out",
            str(tmp_path / "out"),
            "--no-log-file",
            *options,
        ],
    )
    copied_conf = tmp_path / "out" / "mon_ref" / "processing_configuration.json"
    return result, json.loads(copied_conf.read_text(encoding="utf-8"))


def test_process_reports_ce90_and_ce95_by_default(tmp_path, monkeypatch):
    result, conf = _process(tmp_path, monkeypatch)

    assert result.exit_code == 0, result.output
    assert _FakeApi.configuration.accuracy_analysis_configuration.ce_levels == [90.0, 95.0]
    assert "  CE90: 9.000\n  CE95: 9.500\n" in result.output
    assert conf["processing_configuration"]["accuracy_analysis"]["ce_levels"] == [90, 95]


def test_process_ce_levels_option_overrides_the_configuration(tmp_path, monkeypatch):
    result, conf = _process(tmp_path, monkeypatch, "--ce-levels", "99.7,90,95")

    assert result.exit_code == 0, result.output
    assert _FakeApi.configuration.accuracy_analysis_configuration.ce_levels == [90.0, 95.0, 99.7]
    assert "  CE90: 9.000\n  CE95: 9.500\n  CE99.7: 9.970\n" in result.output
    # the configuration copied next to the results is the one that ran
    assert conf["processing_configuration"]["accuracy_analysis"]["ce_levels"] == [90.0, 95.0, 99.7]


def test_process_rejects_invalid_ce_levels(tmp_path, monkeypatch):
    monkeypatch.setattr(commands, "KariosAPI", _FakeApi)
    for name in ("mon.tif", "ref.tif"):
        (tmp_path / name).touch()

    result = CliRunner().invoke(
        commands.cli,
        ["process", str(tmp_path / "mon.tif"), str(tmp_path / "ref.tif"), "--ce-levels", "0,50"],
    )

    assert result.exit_code == 2
    assert "--ce-levels" in result.output
