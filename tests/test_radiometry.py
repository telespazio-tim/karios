#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the shared radiometric stretch."""

import numpy as np
import pytest

from karios.core.radiometry import fast_percentile, laplacian_to_uint8, to_uint8


def _texture(size=64, seed=0):
    return np.random.default_rng(seed).uniform(0, 1, size=(size, size)).astype(np.float32)


def _spread(arr):
    """Dynamic range actually occupied by the bulk of the image."""
    return float(np.percentile(arr, 98) - np.percentile(arr, 2))


def test_uint8_input_is_returned_untouched():
    """Already-8-bit data must not be re-stretched."""
    arr = np.arange(256, dtype=np.uint8).reshape(16, 16)

    assert to_uint8(arr) is arr


def test_float_zero_to_one_uses_the_full_range():
    """A well-formed float raster must not be collapsed into a few DN values."""
    out = to_uint8(_texture())

    assert out.dtype == np.uint8
    assert _spread(out) > 200


def test_a_single_outlier_does_not_collapse_the_stretch():
    """One extreme pixel must not compress the rest of the image."""
    arr = _texture()
    arr[0, 0] = 50.0

    assert _spread(to_uint8(arr)) > 200


def test_a_single_infinity_does_not_collapse_the_stretch():
    """+Inf must be excluded from the statistics, not propagated through them."""
    arr = _texture()
    arr[3, 3] = np.inf

    assert _spread(to_uint8(arr)) > 200


def test_nan_is_excluded_from_the_statistics():
    """NaN must not leak into the percentile computation."""
    arr = _texture()
    arr[5, 5] = np.nan

    assert _spread(to_uint8(arr)) > 200


def test_all_non_finite_gives_zeros():
    """An unusable array degrades to black rather than raising."""
    arr = np.full((8, 8), np.nan, dtype=np.float32)

    assert np.array_equal(to_uint8(arr), np.zeros((8, 8), np.uint8))


def test_flat_image_gives_zeros():
    """A constant array has no range to stretch, and must not divide by zero."""
    out = to_uint8(np.full((8, 8), 3.5, dtype=np.float32))

    assert out.dtype == np.uint8
    assert np.array_equal(out, np.zeros((8, 8), np.uint8))


def test_single_finite_pixel_gives_zeros():
    """One usable pixel cannot define a range either."""
    arr = np.full((8, 8), np.inf, dtype=np.float32)
    arr[0, 0] = 0.5

    assert np.array_equal(to_uint8(arr), np.zeros((8, 8), np.uint8))


def test_narrower_percentiles_saturate_more():
    """The percentile window is honoured rather than ignored."""
    arr = _texture()

    tight = to_uint8(arr, percentiles=(40.0, 60.0))
    wide = to_uint8(arr, percentiles=(2.0, 98.0))

    assert tight.std() > wide.std()


def test_integer_input_is_stretched_too():
    """Non-uint8 integers are still converted, just not by the caller's choice."""
    arr = (np.arange(4096, dtype=np.uint16) * 16).reshape(64, 64)

    out = to_uint8(arr)

    assert out.dtype == np.uint8
    assert _spread(out) > 200


def _laplacian_like_response(size=64, seed=0, scale=1000.0):
    """Signed response with the same shape a real cv2.Laplacian(CV_32F) gives:
    mostly small, a few large-magnitude outliers in both directions."""
    rng = np.random.default_rng(seed)
    small = rng.normal(0, 1, size=(size, size))
    small[0, 0] = scale
    small[1, 1] = -scale
    return small.astype(np.float32)


def test_laplacian_zero_response_is_mid_gray():
    """A flat area (zero response) must land at 128, not 0."""
    out = laplacian_to_uint8(np.zeros((8, 8), dtype=np.float32))

    assert np.array_equal(out, np.full((8, 8), 128, np.uint8))


def test_laplacian_response_keeps_its_sign():
    """A negative response must land below 128, a positive one above it -
    CV_8U instead clips every negative response to 0."""
    response = np.array([[-10.0, 10.0]], dtype=np.float32)

    out = laplacian_to_uint8(response)

    assert out[0, 0] < 128 < out[0, 1]


def test_laplacian_outlier_does_not_binarize_the_rest():
    """At power=0 (the non-binarized shape), a couple of extreme responses
    must not compress everything else onto 0/255 - the failure mode measured
    on real imagery with CV_8U (~95%+ of pixels at the two extremes)."""
    response = _laplacian_like_response()

    out = laplacian_to_uint8(response, power=0.0)

    near_extreme = np.count_nonzero((out <= 2) | (out >= 253))
    assert near_extreme / out.size < 0.05


def test_laplacian_default_power_is_near_binary():
    """The default (power=1) deliberately reproduces the old near-binary
    behaviour's cross-sensor matching robustness."""
    response = _laplacian_like_response()

    out = laplacian_to_uint8(response)

    near_extreme = np.count_nonzero((out <= 2) | (out >= 253))
    assert near_extreme / out.size > 0.9


def test_laplacian_is_monotonic():
    """The mapping is arcsinh (strictly increasing) composed with a positive
    linear rescale, so it must never decrease as the response increases -
    checked across a wide, log-spaced range of magnitudes so both the
    typical and the extreme regime are covered in one array."""
    magnitudes = np.geomspace(0.1, 10000.0, 50)
    response = np.concatenate([-magnitudes[::-1], [0.0], magnitudes]).astype(np.float32)
    response = response.reshape(1, -1)

    out = laplacian_to_uint8(response)

    assert np.all(np.diff(out[0].astype(int)) >= 0)


def test_laplacian_weak_texture_stays_separable():
    """At power=0, low-contrast regions must not be crushed toward a single
    value - a percentile-bound sigmoid does exactly that when the tile also
    contains much stronger edges elsewhere, starving goodFeaturesToTrack of
    anything to find in the weak region."""
    response = np.array([[0.05, 0.1, 0.15, 0.2]], dtype=np.float32)

    out = laplacian_to_uint8(response, power=0.0)

    assert len(set(out[0].tolist())) == 4


def test_laplacian_narrower_percentile_saturates_more():
    """At power=0 (so the shaping step doesn't itself already saturate
    everything), `percentile` calibrates contrast the same way `to_uint8`'s
    percentiles calibrate the raw-image stretch - a tighter window must use
    more of the range, not less."""
    response = _laplacian_like_response()

    tight = laplacian_to_uint8(response, percentile=60.0, power=0.0)
    wide = laplacian_to_uint8(response, percentile=99.9, power=0.0)

    assert tight.std() > wide.std()


def test_laplacian_output_is_scale_invariant():
    """Multiplying the whole response by a constant must not change the
    output at all - the bug an unnormalized fixed gain on the asinh output
    had: contrast depended on each tile's own absolute magnitude (which
    varies tile to tile and sensor to sensor), not just the shape of its
    response distribution."""
    response = _laplacian_like_response()

    out_small = laplacian_to_uint8(response * 0.001)
    out_large = laplacian_to_uint8(response * 1000.0)

    assert np.array_equal(out_small, out_large)


def test_laplacian_sparse_edges_on_a_mostly_flat_tile_are_not_discarded():
    """A tile that is flat almost everywhere, with a small sharp feature,
    must still saturate that feature - not fall back to uniform gray just
    because the response is zero at the default 98th percentile."""
    response = np.zeros((64, 64), dtype=np.float32)
    response[10, 10] = 5.0
    response[10, 11] = -5.0

    out = laplacian_to_uint8(response)

    assert out[10, 10] > 128
    assert out[10, 11] < 128


def test_laplacian_uniform_nonzero_response_does_not_divide_by_zero():
    """A perfectly uniform response has itself as the median magnitude
    (ratio 1), so it must produce a finite, sensible constant rather than
    raising a division error."""
    out = laplacian_to_uint8(np.full((8, 8), 5.0, dtype=np.float32))

    assert out.dtype == np.uint8
    value = int(out[0, 0])
    assert np.array_equal(out, np.full((8, 8), value, np.uint8))
    assert value > 128


def test_laplacian_binary_fast_path_matches_the_general_formula():
    """power >= 1 skips the percentile and float64 work: its output must still be
    exactly what the signed power law gives at exponent 0, sign(y) * 127 + 128."""
    rng = np.random.default_rng(0)
    response = rng.normal(size=(64, 64)).astype(np.float32)
    response[rng.random((64, 64)) < 0.2] = 0.0
    expected = (np.sign(response) * 127.0 + 128.0).astype(np.uint8)

    for power in (1.0, 1.5):
        out = laplacian_to_uint8(response, power=power)
        assert out.dtype == np.uint8
        assert np.array_equal(out, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "single row"])
def test_laplacian_binary_fast_path_on_every_layout_and_special_value(dtype, layout):
    """The OpenCV path (contiguous 2-D float32) and the numpy one give the same bytes,
    NaN and signed zero included: 128 for both, as sign() would give."""
    rng = np.random.default_rng(1)
    response = rng.normal(size=(301, 257)).astype(dtype)
    response[rng.random(response.shape) < 0.2] = 0.0
    response.flat[:7] = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-45, -1e-45]
    if layout == "strided":
        response = response[:, ::2]
    elif layout == "single row":
        response = response[:1]
    expected = np.full(response.shape, 128, dtype=np.uint8)
    expected[response > 0] = 255
    expected[response < 0] = 1

    out = laplacian_to_uint8(response, power=1.0)

    assert out.dtype == np.uint8 and out.shape == response.shape
    assert np.array_equal(out, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("size", [1, 2, 7, 1001])
@pytest.mark.parametrize("q", [0, 0.5, 2, 50, 98, 99.5, 100, [2, 98], [0.5, 99.5]])
def test_fast_percentile_is_np_percentile_bit_for_bit(dtype, size, q):
    """The histogram percentile gives np.percentile's value, type and dtype."""
    rng = np.random.default_rng(size)
    for high in (1, 5, 256, np.iinfo(dtype).max):
        array = rng.integers(0, high, size, endpoint=True).astype(dtype)
        exclude = rng.random(size) < 0.3
        exclude[0] = False
        for excluded in (None, exclude):
            kept = array if excluded is None else array[~excluded]
            expected = np.percentile(kept, q)
            got = fast_percentile(array, q, excluded)
            assert type(got) is type(expected)
            assert np.asarray(got).dtype == np.asarray(expected).dtype
            assert np.array_equal(got, expected)


def test_fast_percentile_falls_back_to_np_percentile_for_other_dtypes():
    array = np.array([[1.5, -2.0], [7.25, 3.0]])
    exclude = np.array([[False, True], [False, False]])

    assert fast_percentile(array, 50, exclude) == np.percentile([1.5, 7.25, 3.0], 50)
