#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the key point selection of the accuracy statistics."""

import logging

import numpy as np
import pandas as pd
import pytest

from karios.accuracy_analysis.accuracy_statistics import GeometricStat, ce_key, ce_label
from karios.core.configuration import AccuracyAnalysisConfiguration

# score, zncc_score, dx, dy of six key points
_POINTS = pd.DataFrame(
    {
        "score": [0.9, 0.9, 0.9, 0.9, 0.2, 0.9],
        "zncc_score": [0.95, 0.85, 0.5, np.nan, 0.99, 0.8],
        "dx": [1.0, 2.0, 30.0, 40.0, 50.0, 3.0],
        "dy": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
)


def _stats(points=_POINTS, **conf):
    stats = GeometricStat(AccuracyAnalysisConfiguration(confidence_threshold=0.4, **conf), points)
    stats.compute_stats(nb_pixels=100)
    return stats


def test_without_zncc_threshold_statistics_use_klt_score_only():
    stats = _stats()
    assert stats.zncc_threshold is None
    assert sorted(stats.v_x_th) == [1.0, 2.0, 3.0, 30.0, 40.0]


def test_zncc_threshold_keeps_confident_key_points_with_zncc_at_least_threshold():
    stats = _stats(zncc_threshold=0.8)
    # 0.5 is below the threshold, NaN (no ZNCC) does not pass, 0.99 has a low KLT score
    assert sorted(stats.v_x_th) == [1.0, 2.0, 3.0]
    assert stats.sample_pixel == 3
    assert stats.mean_x == pytest.approx(2.0)
    assert stats.compute_percentile(0.9, 1.0) <= 3.0


def test_zncc_threshold_without_zncc_score_falls_back_to_klt_score(caplog):
    caplog.set_level(logging.WARNING)
    stats = _stats(_POINTS.drop(columns="zncc_score"), zncc_threshold=0.8)
    assert stats.zncc_threshold is None
    assert sorted(stats.v_x_th) == [1.0, 2.0, 3.0, 30.0, 40.0]
    assert "zncc_threshold 0.8 is ignored" in caplog.text


@pytest.mark.parametrize(
    "level, label, key",
    [
        (90.0, "CE90", "ce90"),
        (95, "CE95", "ce95"),
        (99.7, "CE99.7", "ce99.7"),
        (50.0, "CE50", "ce50"),
    ],
)
def test_ce_label_and_key(level, label, key):
    assert ce_label(level) == label
    assert ce_key(level) == key


def _radial_stats(radii, **conf):
    """Statistics on key points displaced along x by `radii` pixels."""
    points = pd.DataFrame({"score": 1.0, "dx": radii, "dy": 0.0})
    return _stats(points, **conf)


def test_compute_ce_gives_the_configured_levels():
    stats = _radial_stats(np.arange(1.0, 101.0), ce_levels=[99.7, 90, 95])
    ce = stats.compute_ce(1.0)
    assert list(ce) == [90.0, 95.0, 99.7]
    # same values as before levels were configurable
    assert ce[90.0] == stats.compute_percentile(0.9, 1.0)
    assert ce[95.0] == stats.compute_percentile(0.95, 1.0)
    assert ce[90.0] <= ce[95.0] <= ce[99.7]


def test_compute_ce_on_a_known_distribution():
    """100 key points at 1..100 px: CE<p> is the p-th smallest radius, interpolated."""
    stats = _radial_stats(np.arange(1.0, 101.0), ce_levels=[90, 95, 99.7])
    ce = stats.compute_ce(2.0)  # 2 m pixels
    assert ce[90.0] == pytest.approx(180.0)
    assert ce[95.0] == pytest.approx(190.0)
    # 99.7 % of 100 points: between the 99th and 100th radius, 70 % of the way
    assert ce[99.7] == pytest.approx(2.0 * (99.0 + 0.7))


def test_compute_ce_with_explicit_levels_overrides_the_configured_ones():
    stats = _radial_stats(np.arange(1.0, 101.0))
    assert list(stats.compute_ce(1.0)) == [90.0, 95.0]
    assert list(stats.compute_ce(1.0, levels=[50.0])) == [50.0]


def test_compute_ce_without_key_point_is_nan():
    points = pd.DataFrame({"score": [0.1, 0.2], "dx": [1.0, 2.0], "dy": [0.0, 0.0]})
    stats = _stats(points, ce_levels=[90, 99.7])
    ce = stats.compute_ce(1.0)
    assert list(ce) == [90.0, 99.7]
    assert all(np.isnan(value) for value in ce.values())
