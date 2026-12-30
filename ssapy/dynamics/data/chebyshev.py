"""Piecewise Chebyshev series in time: the one representation of all
time-dependent data in :mod:`ssapy.dynamics`.

JPL ephemerides and orientation kernels are already piecewise Chebyshev, so
:class:`Exact` keeps their segments (restricted to the bound span) and
reproduces the kernel to rounding.  :class:`Smooth` re-fits the data over the
span with as few, as high-degree pieces as needed to meet a tolerance; a
single piece is C-infinity, which is what gradient-based optimisers want, and
is much smaller to embed in a CasADi graph.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["Exact", "Smooth", "ChebyshevSeries", "fit_chebyshev"]

#: Above this many pieces the CasADi graph gets large; a warning suggests alternatives.
_CASADI_PIECE_WARNING = 500


@dataclass(frozen=True)
class Exact:
    """Use the source's native representation unchanged (bit-for-bit with
    SSAPy's legacy evaluation).  Segment boundaries make the result only
    C^1 in time, so sources using it report ``smooth = False``."""


@dataclass(frozen=True)
class Smooth:
    """Re-fit the data over the bound span.

    Parameters
    ----------
    tol : float
        Maximum absolute error, in the source's units (metres for positions,
        radians for angles), checked on a dense grid.
    max_degree : int
        Largest polynomial degree per piece before the span is split.
    pad : float
        Seconds added on both sides of the span before fitting.
    """
    tol: float = 1e-3
    max_degree: int = 80
    pad: float = 600.0


def chebyshev_nodes(n):
    return np.cos(np.pi * (np.arange(n) + 0.5) / n)


def _clenshaw(xp, s, coef):
    """sum_k coef[k] T_k(s) with coef a sequence of vectors (numeric or backend)."""
    n = len(coef)
    if n == 1:
        return coef[0] + 0.0 * s
    b1 = 0.0
    b2 = 0.0
    for k in range(n - 1, 0, -1):
        b1, b2 = 2.0 * s * b1 - b2 + coef[k], b1
    return s * b1 - b2 + coef[0]


class ChebyshevSeries:
    """Uniform piecewise Chebyshev series ``f(t)`` with ``ncomp`` components.

    Parameters
    ----------
    t0 : float
        Start of the first piece, model seconds.
    dt : float
        Length of each piece, seconds.
    coef : ndarray, shape (npiece, ncoef, ncomp)
    """

    def __init__(self, t0, dt, coef):
        coef = np.asarray(coef, dtype=float)
        if coef.ndim == 2:
            coef = coef[:, :, None]
        self.t0, self.dt, self.coef = float(t0), float(dt), np.ascontiguousarray(coef)

    @property
    def npiece(self):
        return self.coef.shape[0]

    @property
    def ncoef(self):
        return self.coef.shape[1]

    @property
    def ncomp(self):
        return self.coef.shape[2]

    @property
    def t1(self):
        return self.t0 + self.dt * self.npiece

    def __repr__(self):
        return f"ChebyshevSeries({self.npiece} pieces x {self.ncoef} coefficients x {self.ncomp})"

    def evaluate(self, xp, t):
        """Value at model time ``t`` (backend scalar) as a backend vector."""
        n = self.npiece
        if n == 1:
            s = 2.0 * (t - self.t0) / self.dt - 1.0
            return _clenshaw(xp, s, [xp_const(xp, c) for c in self.coef[0]])
        if xp.name == "casadi" and n > _CASADI_PIECE_WARNING:
            import warnings
            warnings.warn(
                f"{n} Chebyshev pieces embedded in a CasADi graph; bind to a shorter TimeSpan or use a "
                "Smooth(tol) data source for a compact, smooth model", stacklevel=3)
        i = xp.clip(xp.floor((t - self.t0) / self.dt), 0.0, n - 1.0)
        s = 2.0 * (t - self.t0 - i * self.dt) / self.dt - 1.0
        flat = xp.take(self.coef.reshape(n, -1), i)          # (ncoef*ncomp,)
        nc = self.ncomp
        coef = [flat[k * nc:(k + 1) * nc] for k in range(self.ncoef)]
        return _clenshaw(xp, s, coef)

    def evaluate_numpy(self, t):
        """Vectorised NumPy evaluation at an array of times, shape (..., ncomp)."""
        t = np.asarray(t, dtype=float)
        i = np.clip(np.floor((t - self.t0) / self.dt), 0, self.npiece - 1).astype(int)
        s = 2.0 * (t - self.t0 - i * self.dt) / self.dt - 1.0
        c = self.coef[i]                                       # (..., ncoef, ncomp)
        b1 = np.zeros(t.shape + (self.ncomp,))
        b2 = np.zeros_like(b1)
        for k in range(self.ncoef - 1, 0, -1):
            b1, b2 = 2.0 * s[..., None] * b1 - b2 + c[..., k, :], b1
        return s[..., None] * b1 - b2 + c[..., 0, :]

    def derivative(self):
        """Exact time derivative (per second) as a new series."""
        d = np.polynomial.chebyshev.chebder(self.coef, axis=1) * (2.0 / self.dt)
        if d.shape[1] == 0:
            d = np.zeros((self.npiece, 1, self.ncomp))
        return ChebyshevSeries(self.t0, self.dt, d)

    def restrict(self, start, end):
        """Pieces overlapping ``[start, end]``."""
        i0 = int(np.clip(np.floor((start - self.t0) / self.dt), 0, self.npiece - 1))
        i1 = int(np.clip(np.floor((end - self.t0) / self.dt), 0, self.npiece - 1))
        return ChebyshevSeries(self.t0 + i0 * self.dt, self.dt, self.coef[i0:i1 + 1])

    def __add__(self, other):
        if not isinstance(other, ChebyshevSeries):
            return NotImplemented
        if self.npiece == other.npiece and np.isclose(self.t0, other.t0) and np.isclose(self.dt, other.dt):
            n = max(self.ncoef, other.ncoef)
            a = np.pad(self.coef, ((0, 0), (0, n - self.ncoef), (0, 0)))
            b = np.pad(other.coef, ((0, 0), (0, n - other.ncoef), (0, 0)))
            return ChebyshevSeries(self.t0, self.dt, a + b)
        return NotImplemented

    def __neg__(self):
        return ChebyshevSeries(self.t0, self.dt, -self.coef)

    def scaled(self, factor):
        return ChebyshevSeries(self.t0, self.dt, self.coef * factor)


def xp_const(xp, c):
    """Backend constant vector from a NumPy array (CasADi needs DM)."""
    if xp.name == "casadi":
        return xp.ca.DM(np.asarray(c, dtype=float))
    if xp.name == "jax":
        return xp.jnp.asarray(c)
    return np.asarray(c, dtype=float)


def fit_chebyshev(func, start, end, tol, max_degree=80, max_pieces=4096):
    """Adaptive piecewise Chebyshev fit of ``func`` (vectorised NumPy
    callable: times -> (n, ncomp)) over ``[start, end]``.

    Uses the fewest equal pieces for which some degree <= ``max_degree``
    meets ``tol`` (absolute) on a check grid four times denser than the nodes.
    """
    npiece = 1
    while npiece <= max_pieces:
        dt = (end - start) / npiece
        best = None
        for deg in _degree_ladder(max_degree):
            nodes = chebyshev_nodes(deg + 1)
            check = np.linspace(-1, 1, 4 * (deg + 1) + 1)
            coefs = []
            err = 0.0
            for j in range(npiece):
                a = start + j * dt
                vals = np.asarray(func(a + (nodes + 1) * dt / 2))
                c = np.polynomial.chebyshev.chebfit(nodes, vals, deg)
                ref = np.asarray(func(a + (check + 1) * dt / 2))
                err = max(err, np.max(np.abs(np.polynomial.chebyshev.chebval(check, c).T - ref)))
                coefs.append(c)
                if err > tol:
                    break
            if err <= tol:
                best = np.array(coefs)
                break
        if best is not None:
            if best.ndim == 2:
                best = best[:, :, None]
            return ChebyshevSeries(start, dt, best)
        npiece *= 2
    raise RuntimeError(
        f"could not fit to tol={tol} with {max_pieces} pieces of degree <= {max_degree}; the data are "
        "probably not smooth at that level (e.g. linearly interpolated IERS UT1) -- raise tol")


def _degree_ladder(max_degree):
    d = 8
    out = []
    while d < max_degree:
        out.append(d)
        d = int(d * 1.5)
    out.append(max_degree)
    return out
