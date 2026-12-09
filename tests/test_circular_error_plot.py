#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the circular error plot axes limits."""

from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import pyplot as plt

from karios.accuracy_analysis.accuracy_statistics import GeometricStat
from karios.core.configuration import CEPlotConfiguration
from karios.core.image import GdalRasterImage
from karios.report.circular_error_plot import CircularErrorPlot


def _scatter_limits(**conf_kwargs):
    rng = np.random.default_rng(0)
    stats = Mock(spec=GeometricStat)
    stats.v_x_th = rng.normal(0, 1, 200)
    stats.v_y_th = rng.normal(0, 1, 200)
    stats.compute_percentile.return_value = 1.5

    conf = CEPlotConfiguration(fig_size=4, ce_scatter_colormap="jet", **conf_kwargs)
    plot = CircularErrorPlot(
        conf, Mock(spec=GdalRasterImage), Mock(spec=GdalRasterImage), stats, None, None
    )
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    plot._ce_scatter(axes)  # pylint: disable=protected-access
    limits = axes.get_xlim(), axes.get_ylim()
    plt.close(plot._figure)  # pylint: disable=protected-access
    return limits, max(np.abs(stats.v_x_th).max(), np.abs(stats.v_y_th).max())


def test_default_axes_limits_are_symmetric_on_data():
    (xlim, ylim), data_limit = _scatter_limits()
    assert xlim == pytest.approx((-data_limit, data_limit))
    assert ylim == pytest.approx((-data_limit, data_limit))


def test_configured_axes_limit_is_centered():
    (xlim, ylim), _ = _scatter_limits(ce_scatter_limit=2.0)
    assert xlim == (-2.0, 2.0)
    assert ylim == (-2.0, 2.0)


def test_every_key_point_gets_a_non_negative_density_color():
    """Every key point is drawn, with a color that is a key point count.

    A dense core with sparse outliers: out of the grid cell centers the
    interpolation gives NaN (undrawn key point), and near sparse cells the
    spline undershoots below 0.
    """
    rng = np.random.default_rng(0)
    stats = Mock(spec=GeometricStat)
    stats.v_x_th = np.concatenate([rng.normal(0, 0.3, 2000), rng.uniform(-6, 6, 20)])
    stats.v_y_th = np.concatenate([rng.normal(0, 0.3, 2000), rng.uniform(-6, 6, 20)])
    stats.compute_percentile.return_value = 0.5

    conf = CEPlotConfiguration(fig_size=4, ce_scatter_colormap="jet")
    plot = CircularErrorPlot(
        conf, Mock(spec=GdalRasterImage), Mock(spec=GdalRasterImage), stats, None, None
    )
    axes = plot._figure.add_subplot()  # pylint: disable=protected-access
    scatter = plot._ce_scatter(axes)  # pylint: disable=protected-access
    plt.close(plot._figure)  # pylint: disable=protected-access
    colors = np.ma.filled(scatter.get_array(), np.nan)
    assert np.isfinite(colors).all()
    assert (colors >= 0).all()
