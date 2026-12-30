"""Position sources for celestial bodies (GCRF, metres).

* :class:`SpkBody` -- JPL DE ephemeris (the same kernels SSAPy's
  :mod:`ssapy.body` uses), exact segments or a smooth re-fit over the span.
* :class:`AnalyticSun`, :class:`AnalyticMoon` -- Montenbruck & Gill low
  precision series, identical to :func:`ssapy.utils.sunPos` (``fast=True``)
  and :func:`ssapy.utils.moonPos`.  Analytic, smooth, need no span; these
  are what SSAPy's radiation-pressure and drag models use.
"""

import numpy as np

from ..core import Component
from .chebyshev import ChebyshevSeries, Exact, Smooth, fit_chebyshev

__all__ = ["PositionSource", "SpkBody", "AnalyticSun", "AnalyticMoon", "Origin", "SPK_CHAINS"]

# Seconds past J2000 (TDB, approximated by TT as SSAPy does) of GPS time 0.
_GPS0_J2000 = 51.184 - 630763200.0

SPK_CHAINS = {
    "moon": ((3, 301, 1), (3, 399, -1)),
    "sun": ((0, 10, 1), (0, 3, -1), (3, 399, -1)),
    "mercury": ((0, 1, 1), (0, 3, -1), (3, 399, -1)),
    "venus": ((0, 2, 1), (0, 3, -1), (3, 399, -1)),
    "mars": ((0, 4, 1), (0, 3, -1), (3, 399, -1)),
    "jupiter": ((0, 5, 1), (0, 3, -1), (3, 399, -1)),
    "saturn": ((0, 6, 1), (0, 3, -1), (3, 399, -1)),
    "uranus": ((0, 7, 1), (0, 3, -1), (3, 399, -1)),
    "neptune": ((0, 8, 1), (0, 3, -1), (3, 399, -1)),
}


class PositionSource(Component):
    """Something with ``position(xp, t) -> (3,)`` in GCRF metres."""

    def position(self, xp, t):
        raise NotImplementedError

    def position_numpy(self, t):
        """Vectorised NumPy evaluation at an array of model times, (n, 3)."""
        from ..backends import get_backend
        xp = get_backend("numpy")
        return np.array([self.position(xp, ti) for ti in np.atleast_1d(t)])


class Origin(PositionSource):
    """The GCRF origin (for bodies at the integration centre)."""

    def position(self, xp, t):
        return xp.zeros(3)

    def __repr__(self):
        return "Origin()"


class SpkBody(PositionSource):
    """Geocentric position of a body from the selected JPL DE ephemeris.

    Parameters
    ----------
    name : str
        ``"sun"``, ``"moon"`` or a planet name (barycentre for outer planets,
        as :class:`ssapy.body.PlanetPosition`).
    fit : Exact or Smooth
        ``Exact()`` (default) keeps the kernel's Chebyshev segments over the
        span: identical to :class:`ssapy.body.MoonPosition` etc., C^1 at
        segment boundaries.  ``Smooth(tol)`` re-fits over the span: smooth,
        compact, within ``tol`` metres.
    ephemeris : str, optional
        ``"de440"`` or ``"de430"``; default from
        :func:`ssapy.ephemeris.get_planetary_ephemeris`.
    """

    needs_span = True

    def __init__(self, name, fit=Exact(), ephemeris=None):
        key = str(name).lower()
        if key not in SPK_CHAINS:
            raise ValueError(f"unknown body {name!r}; choose from {sorted(SPK_CHAINS)}")
        if not isinstance(fit, (Exact, Smooth)):
            raise TypeError("fit must be Exact() or Smooth(...)")
        self.name, self.fit, self.ephemeris = key, fit, ephemeris
        self.smooth = isinstance(fit, Smooth)
        self._terms = None

    def __repr__(self):
        return f"SpkBody({self.name!r}, fit={self.fit!r})"

    def _bind(self, span):
        exact = _load_spk_terms(self.name, span.padded(86400.0 * 17), self.ephemeris)
        if isinstance(self.fit, Exact):
            self._terms = exact
        else:
            pad = self.fit.pad
            func = lambda t: _eval_terms(exact, t)  # noqa: E731
            self._terms = [(1.0, fit_chebyshev(func, span.start - pad, span.end + pad,
                                               self.fit.tol, self.fit.max_degree))]

    @property
    def series(self):
        """List of ``(sign, ChebyshevSeries)`` terms summed for the position."""
        self._require_bound()
        return self._terms

    def position(self, xp, t):
        self._require_bound()
        out = None
        for sign, s in self._terms:
            v = s.evaluate(xp, t)
            v = v if sign > 0 else -v
            out = v if out is None else out + v
        return out

    def position_numpy(self, t):
        self._require_bound()
        return _eval_terms(self._terms, t)

    def velocity_numpy(self, t):
        """Velocity [m/s] at model times, from the exact derivative of the series."""
        self._require_bound()
        return _eval_terms([(sign, s.derivative()) for sign, s in self._terms], t)

    def acceleration_numpy(self, t):
        """Acceleration [m/s^2] at model times, from the exact second derivative."""
        self._require_bound()
        return _eval_terms([(sign, s.derivative().derivative()) for sign, s in self._terms], t)


def _eval_terms(terms, t):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.zeros((t.size, 3))
    for sign, s in terms:
        out += sign * s.evaluate_numpy(t)
    return out


def _load_spk_terms(name, span, ephemeris=None):
    """Exact Chebyshev terms (metres, model time) of an SPK chain over span."""
    from ...ephemeris import PlanetaryEphemeris, _open, _path, _jd_text

    eph = PlanetaryEphemeris(ephemeris)
    sec0 = span.epoch + _GPS0_J2000            # seconds past J2000 at model t = 0
    jd_a = 2451545.0 + (sec0 + span.start) / 86400.0
    jd_b = 2451545.0 + (sec0 + span.end) / 86400.0
    for kernel in eph.kernels:
        if kernel.covers(jd_a) and kernel.covers(jd_b):
            reason = None if kernel is eph.kernels[0] else (
                f"span {_jd_text(jd_a)} to {_jd_text(jd_b)} is outside {eph.kernels[0].name}")
            spk = _open(kernel, _path(kernel, reason or "shipped kernel"))
            break
    else:
        from ...ephemeris import EphemerisUnavailableError
        raise EphemerisUnavailableError(
            f"no single {eph.family.upper()} kernel covers {_jd_text(jd_a)} to {_jd_text(jd_b)}")
    terms = []
    for center, target, sign in SPK_CHAINS[name]:
        seg = spk[center, target]
        init, intlen = float(seg._data[0]), float(seg._data[1])
        _, _, coef = seg.load_array()                    # (3, n, ncoef) km
        series = ChebyshevSeries(init - sec0, intlen, np.transpose(coef, (1, 2, 0)) * 1e3)
        terms.append((float(sign), series.restrict(span.start, span.end)))
    return terms


# -- analytic sources -----------------------------------------------------------

def _T_centuries(span_epoch, t):
    # (mjd_tt - 51544.5) / 36525 with mjd_tt = 44244 + (gps + 51.184) / 86400
    c0 = (44244.0 + (span_epoch + 51.184) / 86400.0 - 51544.5) / 36525.0
    return c0 + t / (86400.0 * 36525.0)


class AnalyticSun(PositionSource):
    """Low-precision Sun (MG 3.3.2 with SSAPy's perihelion-drift fix);
    matches :func:`ssapy.utils.sunPos` with ``fast=True``.  ~1e-4 relative."""

    needs_span = True   # only for the epoch; no data is loaded

    def position(self, xp, t):
        self._require_bound()
        T = _T_centuries(self._span.epoch, t)
        M = 6.239998880168239 + 628.3019326367721 * T
        lam = (4.938234585592756 + 0.005642189402906841 * T + M
               + 0.03341335890206922 * xp.sin(M) + 0.00034906585039886593 * xp.sin(2 * M))
        rs = (149.619 - 2.499 * xp.cos(M) - 0.021 * xp.cos(2 * M)) * 1e9
        co, so = np.cos(0.40909280420293637), np.sin(0.40909280420293637)
        cl, sl = xp.cos(lam), xp.sin(lam)
        return xp.stack([rs * cl, rs * sl * co, rs * sl * so])

    def __repr__(self):
        return "AnalyticSun()"


class AnalyticMoon(PositionSource):
    """Low-precision Moon (MG 3.3.2); matches :func:`ssapy.utils.moonPos`."""

    needs_span = True

    def position(self, xp, t):
        self._require_bound()
        T = _T_centuries(self._span.epoch, t)
        sin = xp.sin
        L0 = 3.810335976843669 + 8399.684719711557 * T
        lb = 2.3555473221057053 + 8328.69142518676 * T
        lp = 6.23999591310851 + 628.3019403162209 * T
        D = 5.198467889454092 + 7771.377143901714 * T
        F = 1.6279179861529427 + 8433.46617912181 * T
        dL = (22640 * sin(lb) + 769 * sin(2 * lb) - 4586 * sin(lb - 2 * D) + 2370 * sin(2 * D)
              - 668 * sin(lp) - 412 * sin(2 * F) - 212 * sin(2 * lb - 2 * D) - 206 * sin(lb + lp - 2 * D)
              + 192 * sin(lb + 2 * D) - 165 * sin(lp - 2 * D) + 148 * sin(lb - lp) - 125 * sin(D)
              - 110 * sin(lb + lp) - 55 * sin(2 * F - 2 * D))
        L = L0 + np.deg2rad(1.0) * (dL / 3600)
        beta = np.deg2rad(1.0) * ((
            18520 * sin(F + L - L0 + np.deg2rad(1.0) * ((412 * sin(2 * F) + 541 * sin(lp)) / 3600))
            - 526 * sin(F - 2 * D) + 44 * sin(lb + F - 2 * D) - 31 * sin(-lb + F - 2 * D)
            - 25 * sin(-2 * lb + F) - 23 * sin(lp + F - 2 * D) + 21 * sin(-lb + F)
            + 11 * sin(-lp + F - 2 * D)) / 3600)
        r = 1e3 * (385000 - 20905 * xp.cos(lb) - 3699 * xp.cos(2 * D - lb) - 2956 * xp.cos(2 * D)
                   - 570 * xp.cos(2 * lb) + 246 * xp.cos(2 * lb - 2 * D) - 205 * xp.cos(lp - 2 * D)
                   - 171 * xp.cos(lb + 2 * D) - 152 * xp.cos(lb + lp - 2 * D))
        cb, sb, cL, sL = xp.cos(beta), xp.sin(beta), xp.cos(L), xp.sin(L)
        x, y, z = r * cL * cb, r * sL * cb, r * sb
        eps = 0.40909280420293637
        ce, se = np.cos(eps), np.sin(eps)
        return xp.stack([x, ce * y - se * z, se * y + ce * z])

    def __repr__(self):
        return "AnalyticMoon()"
