"""Gravity: point masses, third bodies, spherical harmonics."""

import numpy as np

from ..core import Dim, Parameter, kernel
from ..data.ephemeris import Origin, PositionSource, SpkBody
from ..data.orientation import EarthOrientation, MoonOrientation, OrientationSource
from .base import Force, central_parameter

__all__ = ["PointMass", "ThirdBody", "SphericalHarmonics", "harmonic_accel_body_frame"]


class PointMass(Force):
    """``-mu (r - s) / |r - s|^3`` for a body at ``position`` (default: origin).

    ``mu`` is the runtime parameter ``mu_<name>`` (default value ``mu``).
    For bodies other than the integration centre use :class:`ThirdBody`,
    which includes the indirect term.
    """

    component_attrs = ("position",)

    def __init__(self, mu, position=None, name="body"):
        self.mu, self.name = float(mu), str(name)
        self.position = Origin() if position is None else position

    def own_parameters(self):
        return (Parameter(f"mu_{self.name}", self.mu, Dim.GM, f"gravitational parameter of {self.name}"),)

    def accel(self, xp, t, r, v, ctx):
        d = r - self.position.position(xp, t)
        return -ctx.p[f"mu_{self.name}"] * d / xp.norm(d) ** 3

    def __repr__(self):
        return f"PointMass({self.name!r})"


class ThirdBody(Force):
    """Third-body perturbation (direct plus indirect term), as
    :class:`ssapy.gravity.AccelThirdBody`.

    Parameters
    ----------
    body : str or PositionSource
        A name (``"moon"``, ``"sun"``, planets) uses :class:`SpkBody` with
        exact segments; pass ``SpkBody("moon", fit=Smooth(1e-3))`` for a
        smooth fit, or any other position source.
    mu : float, optional
        Default of the runtime parameter ``mu_<name>``; SSAPy's constant for
        named bodies and SPK sources.
    name : str, optional
        Body name used for the parameter; taken from the source if possible.
    """

    component_attrs = ("body",)

    def __init__(self, body, mu=None, name=None):
        from ... import constants
        if isinstance(body, str):
            body = SpkBody(body.lower())
        if not isinstance(body, PositionSource):
            raise TypeError("body must be a name or a PositionSource")
        name = name or getattr(body, "name", None)
        if name is None:
            raise ValueError("name is required for a custom position source")
        if mu is None:
            mu = getattr(constants, f"{name.upper()}_MU", None)
            if mu is None:
                raise ValueError(f"no default mu for {name!r}; pass mu=")
        self.body, self.mu, self.name = body, float(mu), str(name)

    def own_parameters(self):
        return (Parameter(f"mu_{self.name}", self.mu, Dim.GM, f"gravitational parameter of {self.name}"),)

    def accel(self, xp, t, r, v, ctx):
        s = self.body.position(xp, t)
        d = s - r
        return -ctx.p[f"mu_{self.name}"] * (s / xp.norm(s) ** 3 - d / xp.norm(d) ** 3)

    def __repr__(self):
        return f"ThirdBody({self.body!r})"


class SphericalHarmonics(Force):
    """Non-central gravity of a body from a spherical-harmonic expansion,
    as :class:`ssapy.gravity.AccelHarmonic` (Montenbruck & Gill 3.29-3.33).

    The central (degree-0) term is excluded, as in SSAPy.  The expansion is
    proportional to the body's GM, so it reads the body's GM parameter
    ``mu_<body>`` (``mu_earth`` / ``mu_moon``, shared with the central term or
    the third-body force) and scales the model's acceleration by
    ``mu / default``: at the default it equals the model-GM value SSAPy's
    legacy class uses, and derivatives with respect to ``mu`` are complete.

    Parameters
    ----------
    coefficients : HarmonicCoefficients or str
        A model or a name: ``"EGM84"``, ``"EGM96"``, ``"EGM2008"``, ``"WGS84"``
        (Earth) or ``"GRGM1200A"`` (Moon, file ``gggrx_1200a_sha.tab``).
    n_max, m_max : int
        Degree and order.
    orientation : OrientationSource, optional
        GCRF -> body-fixed rotation.  Default :class:`EarthOrientation` for
        Earth models, :class:`MoonOrientation` for the Moon model.
    position : PositionSource, optional
        Centre of the body; default the origin (Earth) or ``SpkBody("moon")``.
    body : str, optional
        Name used for the GM parameter; ``"earth"`` or ``"moon"`` by default.
    mu : float, optional
        Default of that parameter (SSAPy's constant for the body).

    Kernels: NumPy calls SSAPy's C++ routine; JAX uses a vectorised recursion
    (compiles in ~0.2 s at any degree); CasADi uses the backend-generic
    unrolled recursion (SX: fine to degree ~100+).
    """

    component_attrs = ("orientation", "position")

    def __init__(self, coefficients="EGM84", n_max=4, m_max=None, orientation=None, position=None,
                 body=None, mu=None):
        from ...gravity import HarmonicCoefficients
        moon = False
        if isinstance(coefficients, str):
            key = coefficients.upper()
            if key in ("GRGM1200A", "GGGRX_1200A_SHA", "MOON"):
                m = n_max if m_max is None else m_max
                coefficients = HarmonicCoefficients.fromTAB("gggrx_1200a_sha.tab", n_max=n_max, m_max=m)
                moon = True
            else:
                coefficients = HarmonicCoefficients.fromEGM(key)
        hc = coefficients
        m_max = n_max if m_max is None else m_max
        n_max = min(int(n_max), hc.n_max)
        m_max = min(int(m_max), hc.m_max, n_max)
        self.coefficients = hc
        self.n_max, self.m_max = n_max, m_max
        self.CS = np.ascontiguousarray(np.array(hc.CS, dtype=float))
        mg = getattr(hc, "MG", None)
        if mg is None:
            from ...constants import EARTH_MU, MOON_MU
            mg = MOON_MU if moon else EARTH_MU
        self.GM = float(mg)
        self.R = float(hc.radius)
        if orientation is None:
            orientation = MoonOrientation() if moon else EarthOrientation()
        if position is None:
            position = SpkBody("moon") if moon else Origin()
        if not isinstance(orientation, OrientationSource):
            raise TypeError("orientation must be an OrientationSource")
        self.orientation, self.position = orientation, position
        self.mu_name, self.mu = central_parameter(body or ("moon" if moon else "earth"), mu)
        self._cache = {}

    def own_parameters(self):
        return (Parameter(self.mu_name, self.mu, Dim.GM, "gravitational parameter (scales the expansion)"),)

    def __repr__(self):
        return f"SphericalHarmonics({self.coefficients.name.strip()!r}, {self.n_max}, {self.m_max})"

    def accel_body_frame(self, xp, rb):
        k = self.kernel(xp)
        if k is not None:
            return k(rb)
        return harmonic_accel_body_frame(xp, rb, self.CS, self.GM, self.R, self.n_max, self.m_max)

    @kernel("numpy")
    def _accel_numpy(self, rb):
        h = self._cache.get("numpy")
        if h is None:
            from ... import _ssapy
            h = self._cache["numpy"] = _ssapy.AccelHarmonic(self.GM, self.R, self.CS.shape[0], self.CS.ctypes.data)
        a = np.empty(3)
        rin = np.ascontiguousarray(rb, dtype=float)
        h.accel(self.n_max, self.m_max, rin.ctypes.data, a.ctypes.data)
        return a

    @kernel("jax")
    def _accel_jax(self, rb):
        k = self._cache.get("jax")
        if k is None:
            k = self._cache["jax"] = _make_jax_kernel(self.CS, self.GM, self.R, self.n_max, self.m_max)
        return k(rb)

    def accel(self, xp, t, r, v, ctx):
        E = self.orientation.matrix(xp, t)
        rb = xp.matmul(E, r - self.position.position(xp, t))
        scale = ctx.p[self.mu_name] / self.mu
        return scale * xp.matmul(xp.transpose(E), self.accel_body_frame(xp, rb))


def harmonic_accel_body_frame(xp, rb, CS, GM, R, n_max, m_max):
    """Backend-generic MG (3.29)-(3.33); loops unroll at trace time."""
    x, y, z = rb[0], rb[1], rb[2]
    rsq = x * x + y * y + z * z
    Rrsqr = R * R / rsq
    x0, y0, z0 = R * x / rsq, R * y / rsq, R * z / rsq
    N = n_max + 2
    V = [[0.0] * N for _ in range(N)]
    W = [[0.0] * N for _ in range(N)]
    V[0][0] = R / xp.sqrt(rsq)
    V[1][0] = z0 * V[0][0]
    for n in range(2, n_max + 2):
        V[n][0] = ((2 * n - 1) * z0 * V[n - 1][0] - (n - 1) * Rrsqr * V[n - 2][0]) / n
    for m in range(1, m_max + 2):
        V[m][m] = (2 * m - 1) * (x0 * V[m - 1][m - 1] - y0 * W[m - 1][m - 1])
        W[m][m] = (2 * m - 1) * (x0 * W[m - 1][m - 1] + y0 * V[m - 1][m - 1])
        if m <= n_max:
            V[m + 1][m] = (2 * m + 1) * z0 * V[m][m]
            W[m + 1][m] = (2 * m + 1) * z0 * W[m][m]
        for n in range(m + 2, n_max + 2):
            V[n][m] = ((2 * n - 1) * z0 * V[n - 1][m] - (n + m - 1) * Rrsqr * V[n - 2][m]) / (n - m)
            W[n][m] = ((2 * n - 1) * z0 * W[n - 1][m] - (n + m - 1) * Rrsqr * W[n - 2][m]) / (n - m)
    ax = ay = az = 0.0
    for m in range(0, m_max + 1):
        for n in range(m, n_max + 1):
            if m == 0:
                C = float(CS[n, 0])
                if C == 0.0:
                    continue
                ax = ax - C * V[n + 1][1]
                ay = ay - C * W[n + 1][1]
                az = az - (n + 1) * C * V[n + 1][0]
            else:
                C, S = float(CS[n, m]), float(CS[m - 1, n])
                f = 0.5 * (n - m + 1) * (n - m + 2)
                ax = ax + 0.5 * (-C * V[n + 1][m + 1] - S * W[n + 1][m + 1]) \
                    + f * (C * V[n + 1][m - 1] + S * W[n + 1][m - 1])
                ay = ay + 0.5 * (-C * W[n + 1][m + 1] + S * V[n + 1][m + 1]) \
                    + f * (-C * W[n + 1][m - 1] + S * V[n + 1][m - 1])
                az = az + (n - m + 1) * (-C * V[n + 1][m] - S * W[n + 1][m])
    k = GM / (R * R)
    return xp.stack([ax * k, ay * k, az * k])


def _make_jax_kernel(CS, GM, R, n_max, m_max):
    """Vectorised-over-order, scanned-over-degree JAX harmonic kernel."""
    import jax
    import jax.numpy as jnp

    N, M = n_max + 2, m_max + 2
    n_idx = np.arange(N)[:, None].astype(float)
    m_idx = np.arange(M)[None, :].astype(float)
    # Constants stay NumPy arrays: the kernel may first be built inside a JAX
    # trace, and jnp arrays created there would leak as tracers when cached.
    a_coef = np.where(n_idx > m_idx, (2 * n_idx - 1) / np.maximum(n_idx - m_idx, 1), 0.0)
    b_coef = np.where(n_idx > m_idx, (n_idx + m_idx - 1) / np.maximum(n_idx - m_idx, 1), 0.0)
    Cn = np.zeros((n_max + 1, M))
    Sn = np.zeros((n_max + 1, M))
    for n in range(n_max + 1):
        for m in range(0, min(n, m_max) + 1):
            Cn[n, m] = CS[n, m]
            if m > 0:
                Sn[n, m] = CS[m - 1, n]
    C = Cn[:, :m_max + 1]
    S = Sn[:, :m_max + 1]
    m_vec = np.arange(M)
    n_col = np.arange(n_max + 1)[:, None].astype(float)
    mm = np.arange(m_max + 1)[None, :].astype(float)
    valid = mm <= n_col
    is0 = mm == 0
    fac = 0.5 * (n_col - mm + 1) * (n_col - mm + 2)
    k = GM / (R * R)

    def accel(rb):
        A, Bc = jnp.asarray(a_coef), jnp.asarray(b_coef)   # per trace, never cached
        x, y, z = rb[0], rb[1], rb[2]
        rsq = x * x + y * y + z * z
        Rr = R * R / rsq
        x0, y0, z0 = R * x / rsq, R * y / rsq, R * z / rsq
        row0V = jnp.zeros(M).at[0].set(R / jnp.sqrt(rsq))
        row0W = jnp.zeros(M)

        def step(carry, n):
            Vm1, Wm1, Vm2, Wm2 = carry
            gV = A[n] * z0 * Vm1 - Bc[n] * Rr * Vm2
            gW = A[n] * z0 * Wm1 - Bc[n] * Rr * Wm2
            dV = (2 * n - 1) * (x0 * jnp.roll(Vm1, 1) - y0 * jnp.roll(Wm1, 1))
            dW = (2 * n - 1) * (x0 * jnp.roll(Wm1, 1) + y0 * jnp.roll(Vm1, 1))
            Vn = jnp.where(m_vec < n, gV, jnp.where(m_vec == n, dV, 0.0))
            Wn = jnp.where(m_vec < n, gW, jnp.where(m_vec == n, dW, 0.0))
            return (Vn, Wn, Vm1, Wm1), (Vn, Wn)

        _, (Vr, Wr) = jax.lax.scan(step, (row0V, row0W, jnp.zeros(M), jnp.zeros(M)), np.arange(1, N))
        V1, W1 = Vr[:n_max + 1], Wr[:n_max + 1]          # rows n+1 for n = 0..n_max
        Vp, Wp = V1[:, 1:m_max + 2], W1[:, 1:m_max + 2]
        V0, W0 = V1[:, :m_max + 1], W1[:, :m_max + 1]
        Vmm = jnp.concatenate([jnp.zeros((n_max + 1, 1)), V1[:, :m_max]], axis=1)
        Wmm = jnp.concatenate([jnp.zeros((n_max + 1, 1)), W1[:, :m_max]], axis=1)
        ax = jnp.where(is0, -C * Vp, 0.5 * (-C * Vp - S * Wp) + fac * (C * Vmm + S * Wmm))
        ay = jnp.where(is0, -C * Wp, 0.5 * (-C * Wp + S * Vp) + fac * (-C * Wmm + S * Vmm))
        az = jnp.where(is0, -(n_col + 1) * C * V0, (n_col - mm + 1) * (-C * V0 - S * W0))
        return k * jnp.stack([jnp.sum(jnp.where(valid, ax, 0.0)),
                              jnp.sum(jnp.where(valid, ay, 0.0)),
                              jnp.sum(jnp.where(valid, az, 0.0))])
    return accel
