"""Body orientation sources: ``matrix(xp, t)`` rotating GCRF vectors into the
body frame (``r_body = E @ r_gcrf``), as :class:`ssapy.body.EarthOrientation`
and :class:`ssapy.body.MoonOrientation`.
"""

import numpy as np

from ..core import Component
from .chebyshev import ChebyshevSeries, Exact, Smooth, fit_chebyshev

__all__ = ["OrientationSource", "FixedOrientation", "EarthOrientation", "MoonOrientation"]

#: Nominal sidereal rotation rate used as the baseline of the GST fit [rad/s].
OMEGA_EARTH = 7.292115146706979e-5


class OrientationSource(Component):

    def matrix(self, xp, t):
        raise NotImplementedError


class FixedOrientation(OrientationSource):
    """Constant orientation (identity by default)."""

    def __init__(self, matrix=None):
        self.E = np.eye(3) if matrix is None else np.asarray(matrix, dtype=float)

    def matrix(self, xp, t):
        return xp.matrix(self.E.tolist())

    def __repr__(self):
        return "FixedOrientation()"


class EarthOrientation(OrientationSource):
    """GCRF -> true-of-date Earth-fixed rotation, ``E = Rz(GST) @ PN``.

    Reproduces :class:`ssapy.body.EarthOrientation` (IAU 1976/1980
    precession-nutation ``erfa.pnm80``, ``erfa.gst94`` with IERS UT1) by
    fitting, over the bound span, the nine PN entries and the residual of GST
    from uniform rotation.  ``fit.tol`` is in radians; the default 1e-9 rad
    is 6 mm at the Earth's surface (4 cm at GEO); one piece covers about a week.
    SSAPy interpolates UT1 linearly between daily IERS values, so tighter
    tolerances need more pieces.  The result is smooth in time.

    :meth:`precession_nutation` exposes PN alone (the true-of-date frame used
    by the drag model).
    """

    needs_span = True

    def __init__(self, fit=Smooth(tol=1e-9, max_degree=60, pad=600.0)):
        if not isinstance(fit, Smooth):
            raise TypeError("EarthOrientation is always fitted: use Smooth(tol=...)")
        self.fit = fit
        self._pn = self._th = None

    def __repr__(self):
        return f"EarthOrientation(fit={self.fit!r})"

    def _bind(self, span):
        import erfa
        from ...utils import iers_interp

        def gps_to_mjd_tt(t):
            return 44244.0 + (span.epoch + t + 51.184) / 86400.0

        def pn(t):
            return np.array([erfa.pnm80(2400000.5, m).ravel() for m in gps_to_mjd_tt(np.atleast_1d(t))])

        def theta(t):
            t = np.atleast_1d(t)
            dut1, _, _ = iers_interp(span.epoch + t)
            g = erfa.gst94(2400000.5, gps_to_mjd_tt(t) + np.atleast_1d(dut1))
            res = g - OMEGA_EARTH * t
            return (np.mod(res + np.pi, 2 * np.pi) - np.pi)[:, None]

        a, b = span.start - self.fit.pad, span.end + self.fit.pad
        self._pn = fit_chebyshev(pn, a, b, self.fit.tol, self.fit.max_degree)
        # Residual is continuous once unwrapped about its value at the start.
        ref = theta(np.array([a]))[0, 0]
        th = lambda t: ref + np.mod(theta(t) - ref + np.pi, 2 * np.pi) - np.pi  # noqa: E731
        self._th = fit_chebyshev(th, a, b, self.fit.tol, self.fit.max_degree)

    def precession_nutation(self, xp, t):
        self._require_bound()
        v = self._pn.evaluate(xp, t)
        return xp.matrix([[v[3 * i + j] for j in range(3)] for i in range(3)])

    def gst(self, xp, t):
        self._require_bound()
        return self._th.evaluate(xp, t)[0] + OMEGA_EARTH * t

    def matrix(self, xp, t):
        g = self.gst(xp, t)
        c, s = xp.cos(g), xp.sin(g)
        Rz = xp.matrix([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        return xp.matmul(Rz, self.precession_nutation(xp, t))


class MoonOrientation(OrientationSource):
    """Lunar principal-axis orientation from the DE440 PCK, as
    :class:`ssapy.body.MoonOrientation`.  ``Exact()`` keeps the kernel's
    Euler-angle segments; ``Smooth(tol)`` (radians) re-fits them."""

    needs_span = True

    def __init__(self, fit=Exact()):
        self.fit = fit
        self.smooth = isinstance(fit, Smooth)
        self._angles = None

    def __repr__(self):
        return f"MoonOrientation(fit={self.fit!r})"

    def _bind(self, span):
        from jplephem.pck import PCK
        from ...utils import find_file
        from .ephemeris import _GPS0_J2000

        pck = PCK.open(find_file("moon_pa_de440_200625.bpc"))
        try:
            seg = pck.segments[0]
            init, intlen, coef = seg._load()           # coef (ncoef reversed, 3, n)
            coef = np.array(coef[::-1])                 # increasing degree
        finally:
            pck.close()
        sec0 = span.epoch + _GPS0_J2000
        exact = ChebyshevSeries(init - sec0, intlen, np.transpose(coef, (2, 0, 1))).restrict(
            span.start - 86400.0, span.end + 86400.0)
        if isinstance(self.fit, Exact):
            self._angles = exact
        else:
            self._angles = fit_chebyshev(exact.evaluate_numpy, span.start - self.fit.pad,
                                         span.end + self.fit.pad, self.fit.tol, self.fit.max_degree)

    def matrix(self, xp, t):
        self._require_bound()
        a = self._angles.evaluate(xp, t)
        c0, s0 = xp.cos(a[0]), xp.sin(a[0])
        c1, s1 = xp.cos(a[1]), xp.sin(a[1])
        c2, s2 = xp.cos(a[2]), xp.sin(a[2])
        # legacy: (Rz(-a0) @ Rx(-a1) @ Rz(-a2)).T with Rz(x)=[[c,s,0],[-s,c,0],[0,0,1]]
        Rz0 = [[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]]
        Rx1 = [[1.0, 0.0, 0.0], [0.0, c1, -s1], [0.0, s1, c1]]
        Rz2 = [[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]]
        M = _mm(_mm(Rz0, Rx1), Rz2)
        return xp.matrix([[M[j][i] for j in range(3)] for i in range(3)])


def _mm(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3)] for i in range(3)]
