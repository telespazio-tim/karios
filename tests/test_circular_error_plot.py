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


def test_configured_axes_limits():
    (xlim, ylim), _ = _scatter_limits(ce_scatter_vmin=-1.0, ce_scatter_vmax=2.0)
    assert xlim == (-1.0, 2.0)
    assert ylim == (-1.0, 2.0)


def test_single_bound_keeps_computed_opposite():
    (xlim, _), data_limit = _scatter_limits(ce_scatter_vmax=10.0)
    assert xlim == pytest.approx((-data_limit, 10.0))


def test_single_bound_beyond_computed_opposite_falls_back_to_auto():
    (xlim, _), data_limit = _scatter_limits(ce_scatter_vmin=100.0)
    assert xlim == pytest.approx((-data_limit, data_limit))
