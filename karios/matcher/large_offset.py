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
"""Modules for large offset matcher"""

import numpy as np
from scipy import fft

from karios.core.image import GdalRasterImage


def phase_cross_correlation(reference_image, moving_image):
    """Whole-pixel shift of `moving_image` against `reference_image`, by phase correlation.

    The shift skimage.registration.phase_cross_correlation(reference_image,
    moving_image)[0] gives, without its error and phase difference metrics,
    which KARIOS does not use and which take two more full-size complex
    products. Real images have Hermitian spectra, so the cross-power spectrum
    is computed on half spectra (rfft2) and inverted to a real correlation
    surface, all in float64 and in place: on two Sentinel-2 10 m tiles it
    peaks at about 2.7 GB and takes 4 s, against about 10 GB and 25 s.

    Args:
        reference_image: 2D array.
        moving_image: 2D array of the same shape.

    Returns:
        tuple[NDArray]: (shift,), the (row, col) shift as float64, in a tuple
            like skimage's result.

    Raises:
        ValueError: if the images differ in shape, or hold NaN values.
    """
    if reference_image.shape != moving_image.shape:
        raise ValueError("images must be same shape")
    shape = reference_image.shape

    product = fft.rfft2(reference_image.astype(np.float64, copy=False), workers=-1)
    moving = fft.rfft2(moving_image.astype(np.float64, copy=False), workers=-1)
    np.conjugate(moving, out=moving)
    product *= moving
    del moving
    # phase normalization, as skimage's default normalization="phase"
    magnitude = np.abs(product)
    np.maximum(magnitude, 100 * np.finfo(np.float64).eps, out=magnitude)
    product /= magnitude
    del magnitude
    correlation = fft.irfft2(product, s=shape, workers=-1, overwrite_x=True)
    del product
    np.abs(correlation, out=correlation)

    peak = np.argmax(correlation)
    if np.isnan(correlation.flat[peak]):
        raise ValueError("NaN values found, please remove NaNs from your input data")
    maxima = np.unravel_index(peak, shape)

    # past the middle, a peak position is a negative shift (circular correlation)
    shift = np.stack(maxima).astype(np.float64)
    midpoint = np.array([np.fix(size / 2) for size in shape])
    shift[shift > midpoint] -= np.array(shape)[shift > midpoint]
    # along a single row or column a shift has no effect
    shift[np.array(shape) == 1] = 0
    return (shift,)


class LargeOffsetMatcher:
    """Class to compute row/col offset between 2 images"""

    def __init__(self, reference_image: GdalRasterImage, monitored_image: GdalRasterImage):
        self._ref = reference_image
        self._mon = monitored_image

    def match(self):
        """Computes row/col offset between 2 images

        Returns:
            [int, int]: row/col (y/x) offset
        """
        # ref and mon parameters are deliberately inverted
        return phase_cross_correlation(self._mon.array, self._ref.array)[
            0
        ]  # , reference_mask=reference_mask, moving_mask=moving_mask)
