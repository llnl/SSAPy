"""Atmospheric density models: Harris-Priester (MG 3.5.2) exact and smooth."""

import numpy as np

from ...constants import EARTH_RADIUS, WGS84_EARTH_FLATTENING
from ..core import Component

__all__ = ["Atmosphere", "HarrisPriester", "HarrisPriesterSmooth", "geodetic_height"]

_H = np.array([
    100.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0, 200.0,
    210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0, 280.0, 290.0, 300.0,
    320.0, 340.0, 360.0, 380.0, 400.0, 420.0, 440.0, 460.0, 480.0, 500.0,
    520.0, 540.0, 560.0, 580.0, 600.0, 620.0, 640.0, 660.0, 680.0, 700.0,
    720.0, 740.0, 760.0, 780.0, 800.0, 840.0, 880.0, 920.0, 960.0, 1000.0])
_RHO_ANTAPEX = np.array([
    4.974e+05, 2.490e+04, 8.377e+03, 3.899e+03, 2.122e+03, 1.263e+03,
    8.008e+02, 5.283e+02, 3.617e+02, 2.557e+02, 1.839e+02, 1.341e+02,
    9.949e+01, 7.488e+01, 5.709e+01, 4.403e+01, 3.430e+01, 2.697e+01,
    2.139e+01, 1.708e+01, 1.099e+01, 7.214e+00, 4.824e+00, 3.274e+00,
    2.249e+00, 1.558e+00, 1.091e+00, 7.701e-01, 5.474e-01, 3.916e-01,
    2.819e-01, 2.042e-01, 1.488e-01, 1.092e-01, 8.070e-02, 6.012e-02,
    4.519e-02, 3.430e-02, 2.632e-02, 2.043e-02, 1.607e-02, 1.281e-02,
    1.036e-02, 8.496e-03, 7.069e-03, 4.680e-03, 3.200e-03, 2.210e-03,
    1.560e-03, 1.150e-03])
_RHO_APEX = np.array([
    4.974e+05, 2.490e+04, 8.710e+03, 4.059e+03, 2.215e+03, 1.344e+03,
    8.758e+02, 6.010e+02, 4.297e+02, 3.162e+02, 2.396e+02, 1.853e+02,
    1.455e+02, 1.157e+02, 9.308e+01, 7.555e+01, 6.182e+01, 5.095e+01,
    4.226e+01, 3.526e+01, 2.511e+01, 1.819e+01, 1.337e+01, 9.955e+00,
    7.492e+00, 5.684e+00, 4.355e+00, 3.362e+00, 2.612e+00, 2.042e+00,
    1.605e+00, 1.267e+00, 1.005e+00, 7.997e-01, 6.390e-01, 5.123e-01,
    4.121e-01, 3.325e-01, 2.691e-01, 2.185e-01, 1.779e-01, 1.452e-01,
    1.190e-01, 9.776e-02, 8.059e-02, 5.741e-02, 4.210e-02, 3.130e-02,
    2.360e-02, 1.810e-02])
_RA_LAG = 0.5235987755982988


def geodetic_height(xp, r, iterations=6, req=EARTH_RADIUS, f=WGS84_EARTH_FLATTENING):
    """Geodetic height [m] by MG (5.87) with a fixed number of iterations
    (SSAPy's C++ iterates to 1 micron; six iterations agree to < 1e-9 m)."""
    e2 = f * (2 - f)
    x, y, z = r[0], r[1], r[2]
    r2 = x * x + y * y
    dz = e2 * z
    N = req
    for _ in range(iterations):
        zdz = z + dz
        slat = zdz / xp.sqrt(r2 + zdz * zdz)
        N = req / xp.sqrt(1 - e2 * slat * slat)
        dz = N * e2 * slat
    zdz = z + dz
    return xp.sqrt(r2 + zdz * zdz) - N


def _interval_index(xp, h, breaks):
    """Index i with breaks[i] <= h < breaks[i+1], clipped to [0, len-2]."""
    idx = 0.0
    for b in breaks[1:-1]:
        idx = idx + xp.where(h >= b, 1.0, 0.0)
    return idx


class Atmosphere(Component):
    """Density ``density(xp, r_tod, sun_tod) -> kg/m^3``, both vectors in the
    true-of-date frame."""

    def density(self, xp, r, sun):
        raise NotImplementedError


class _HarrisPriesterBase(Atmosphere):
    def __init__(self, n=6.0):
        self.n = float(n)

    def _bulge(self, xp, r, sun):
        cl, sl = np.cos(_RA_LAG), np.sin(_RA_LAG)
        ds = xp.norm(sun)
        eb = xp.stack([(sun[0] * cl - sun[1] * sl) / ds, (sun[1] * cl + sun[0] * sl) / ds, sun[2] / ds])
        return (0.5 + 0.5 * xp.dot(r, eb) / xp.norm(r)) ** (self.n / 2)

    def density(self, xp, r, sun):
        h = geodetic_height(xp, r) * 1e-3
        lo, hi = self._log_densities(xp, h)
        return (xp.exp(lo) + (xp.exp(hi) - xp.exp(lo)) * self._bulge(xp, r, sun)) * 1e-12


class HarrisPriester(_HarrisPriesterBase):
    """Harris-Priester density exactly as SSAPy's C++ model: exponential
    between tabulated heights (continuous, kinked at every table height),
    zero above 1000 km.  Below 100 km SSAPy raises; here the lowest interval
    is extrapolated (traced code cannot raise) -- use a termination event.
    ``smooth = False``."""

    smooth = False

    def __init__(self, n=6.0):
        super().__init__(n)
        dh = np.diff(_H)
        self._table_lo = np.column_stack(
            [_H[:-1], np.log(_RHO_ANTAPEX[:-1]), dh / np.log(_RHO_ANTAPEX[:-1] / _RHO_ANTAPEX[1:])])
        self._table_hi = np.column_stack([_H[:-1], np.log(_RHO_APEX[:-1]), dh / np.log(_RHO_APEX[:-1] / _RHO_APEX[1:])])

    def _log_densities(self, xp, h):
        i = _interval_index(xp, h, _H)
        lo = xp.take(self._table_lo, i)
        hi = xp.take(self._table_hi, i)
        return lo[1] - (h - lo[0]) / lo[2], hi[1] - (h - hi[0]) / hi[2]

    def density(self, xp, r, sun):
        h = geodetic_height(xp, r) * 1e-3
        rho = super().density(xp, r, sun)
        return xp.where(h > _H[-1], 0.0, rho)

    def __repr__(self):
        return f"HarrisPriester(n={self.n:g})"


class HarrisPriesterSmooth(_HarrisPriesterBase):
    """Harris-Priester with log-density interpolated by a natural cubic spline
    in height (C^2), extended linearly in log-density beyond 100-1000 km
    (C^2 at the ends).  Agrees with :class:`HarrisPriester` at the table
    heights; between them differs by up to a few percent (the model's own
    accuracy is ~10-30%)."""

    def __init__(self, n=6.0):
        super().__init__(n)
        from scipy.interpolate import CubicSpline
        self._coef = []
        self._ends = []
        for rho in (_RHO_ANTAPEX, _RHO_APEX):
            cs = CubicSpline(_H, np.log(rho), bc_type="natural")
            c = cs.c                                     # (4, 49) highest power first
            self._coef.append(np.column_stack([_H[:-1], c[3], c[2], c[1], c[0]]))
            self._ends.append((float(cs(_H[0])), float(cs(_H[0], 1)), float(cs(_H[-1])), float(cs(_H[-1], 1))))

    def _log_densities(self, xp, h):
        hc = xp.clip(h, _H[0], _H[-1])
        i = _interval_index(xp, hc, _H)
        out = []
        for table, (y0, d0, y1, d1) in zip(self._coef, self._ends):
            row = xp.take(table, i)
            dh = hc - row[0]
            y = row[1] + dh * (row[2] + dh * (row[3] + dh * row[4]))
            y = y + xp.where(h < _H[0], d0 * (h - _H[0]), 0.0) + xp.where(h > _H[-1], d1 * (h - _H[-1]), 0.0)
            out.append(y)
        return out[0], out[1]

    def __repr__(self):
        return f"HarrisPriesterSmooth(n={self.n:g})"
