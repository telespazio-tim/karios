#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the key point selection of the accuracy statistics."""

import logging

import numpy as np
import pandas as pd
import pytest

from karios.accuracy_analysis.accuracy_statistics import GeometricStat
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
