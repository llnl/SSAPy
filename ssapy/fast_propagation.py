"""Compiled JAX propagation engine behind SSAPy's numerical propagators.

:class:`~ssapy.propagator.RK4Propagator`, :class:`~ssapy.propagator.RK8Propagator`,
:class:`~ssapy.propagator.RK78Propagator` and
:class:`~ssapy.propagator.SciPyPropagator` use this engine by default
(``backend="auto"``) when the force model can be represented by :mod:`ssapy.dynamics` (see
:func:`ssapy.dynamics.legacy.from_accel`); otherwise, or with
``backend="legacy"``, they run their original Python loops.  The whole
integration runs as compiled XLA code:

* fixed-step RK4 / RK8 with the legacy tableaux, or adaptive embedded
  RK7(8) (the legacy RK78 tableau and step control, with an optional
  relative tolerance for ``SciPyPropagator`` semantics);
* steps land exactly on each requested time and on maneuver breakpoints
  (no interpolation);
* batches of orbits run in vmapped chunks of :data:`CHUNK` spread over CPU
  threads (``SSAPY_PROPAGATION_THREADS``, default all cores);
* termination at atmospheric burn-up (and so Earth impact) and Moon impact,
  as the legacy propagators do, reported through the validity mask;
* per-orbit ``propkw`` parameters (``area``, ``mass``, ``CR``, ``CD``...);
* state transition matrices and parameter sensitivities by forward-mode
  automatic differentiation.

JAX runs in float64 *only inside the engine* (``jax.enable_x64`` is scoped
to each call), so using these propagators does not change the global JAX
configuration of the calling program.

Bound force models and compiled programs are cached per propagator, aligned
time window (:data:`BUCKET`) and step count, so repeated calls are cheap.  A
first call for a new window compiles (typically 1-4 s), which is why
``backend="auto"`` keeps the legacy loop for small jobs
(:data:`AUTO_MIN_STEPS`).
"""

import numpy as np

from .constants import EARTH_RADIUS, MOON_RADIUS

__all__ = ["jax_available", "Engine", "AUTO_MIN_STEPS", "BUCKET", "CHUNK"]

#: ``backend="auto"`` uses the engine when ``orbits x (time span / step)`` reaches this.
AUTO_MIN_STEPS = 2000
#: Bound force models cover aligned windows of this many seconds (fewer rebinds/compiles).
BUCKET = 32 * 86400.0
#: Orbits per compiled call when a batch is spread over threads.
CHUNK = 10
#: Maximum adaptive steps (accepted or rejected) between two output times.
MAX_ADAPTIVE_STEPS = 1_000_000
_BURNUP_RADIUS = EARTH_RADIUS + 100e3


def jax_available():
    try:
        import jax  # noqa: F401
        return True
    except ImportError:
        return False


def x64():
    """Context manager enabling float64 in JAX for the current thread only."""
    import jax
    ctx = getattr(jax, "enable_x64", None)
    if ctx is None:     # JAX < 0.5
        from jax.experimental import enable_x64 as ctx
    return ctx(True)


def _tableau(method):
    from .propagator import RK8Propagator, RK78Propagator
    if method == "rk8":
        return np.asarray(RK8Propagator.c), np.asarray(RK8Propagator.a), np.asarray(RK8Propagator.b8), None
    if method == "rk78":
        return (np.asarray(RK8Propagator.c), np.asarray(RK8Propagator.a), np.asarray(RK8Propagator.b8),
                np.asarray(RK78Propagator.b7))
    if method == "rk4":
        c = np.array([0.0, 0.5, 0.5, 1.0])
        a = np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1.0, 0]], dtype=float)
        return c, a, np.array([1.0, 2.0, 2.0, 1.0]) / 6.0, None
    raise ValueError(method)


def _rk_stages(f, method):
    """``stages(x, t, h, p) -> K`` for an explicit RK tableau, written as a loop
    over stages (``lax.fori_loop``) so the force model is traced once:
    ``k_i = f(t + c_i h, x + h a_i . k)`` -- the legacy formula."""
    import jax
    import jax.numpy as jnp
    c, a, _, _ = _tableau(method)
    S = len(c)

    def stages(x, t, h, p):
        A, C = jnp.asarray(a), jnp.asarray(c)

        def stage(i, K):
            return K.at[i].set(f(t + C[i] * h, x + h * (A[i] @ K), None, p))

        return jax.lax.fori_loop(0, S, stage, jnp.zeros((S, x.shape[0])))
    return stages


def _fixed_step(f, method):
    import jax.numpy as jnp
    stages = _rk_stages(f, method)
    b = _tableau(method)[2]

    def step(x, t, h, p):
        return x + h * (jnp.asarray(b) @ stages(x, t, h, p))
    return step


def _bucket_size(n):
    b = 64
    while b < n:
        b *= 2
    return b


def _pad(a, n):
    """``a`` padded to length ``n`` by repeating its last element."""
    a = np.asarray(a)
    return np.concatenate([a, np.repeat(a[-1:], n - a.size)]) if a.size < n else a


def _stops(t0, times, breakpoints):
    """Sorted (in the propagation direction) stop times: the requested times
    plus maneuver breakpoints strictly between ``t0`` and the last time.
    Returns (stops, index of each requested time within stops)."""
    direction = 1.0 if times[-1] >= t0 else -1.0
    lo, hi = sorted((t0, times[-1]))
    bps = np.asarray([b for b in breakpoints if np.isfinite(b) and lo < b < hi], dtype=float)
    stops = np.unique(np.concatenate([times, bps]))
    stops = stops if direction > 0 else stops[::-1]
    pos = {float(s): i for i, s in enumerate(stops)}
    return stops, np.array([pos[float(t)] for t in times], dtype=int)


def _fixed_plan(t0, stops, h):
    """Per-step sizes from ``t0`` through ``stops`` and the step index reached
    at each stop."""
    dts, idx, prev, n = [], [], t0, 0
    for t in stops:
        k = max(1, int(np.ceil(abs(t - prev) / h - 1e-9))) if t != prev else 0
        if k:
            dts.extend([(t - prev) / k] * k)
        n += k
        idx.append(n)
        prev = t
    return np.asarray(dts, dtype=float), np.asarray(idx, dtype=int)


def _threads():
    import os
    env = os.environ.get("SSAPY_PROPAGATION_THREADS")
    return max(1, int(env)) if env else (os.cpu_count() or 1)


def _run_chunked(run, x0, shared, params):
    """Run the vmapped program on equal-size chunks of orbits, in parallel
    threads.  JAX releases the GIL while executing; on CPU spreading a batch
    over cores helps far more than vectorising one large batch."""
    n = x0.shape[0]
    workers = _threads()
    size = min(CHUNK, max(1, -(-n // workers)))
    pad = (-n) % size
    if pad:   # copies of the last orbit, so every chunk shares one compiled program
        x0 = np.concatenate([x0, np.repeat(x0[-1:], pad, axis=0)])
        params = {k: np.concatenate([v, np.repeat(v[-1:], pad)]) for k, v in params.items()}

    def call(i):
        sl = slice(i, i + size)
        with x64():      # thread-local, so entered in each worker
            xs, ok = run(x0[sl], *shared, {k: v[sl] for k, v in params.items()})
            return np.asarray(xs), np.asarray(ok)

    starts = list(range(0, n + pad, size))
    first = call(starts[0])                  # compiles once before going parallel
    rest = []
    if len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(starts) - 1)) as ex:
            rest = list(ex.map(call, starts[1:]))
    xs = np.concatenate([first[0]] + [r[0] for r in rest])[:n]
    ok = np.concatenate([first[1]] + [r[1] for r in rest])[:n]
    return xs, ok


class Engine:
    """JAX propagation of a legacy ``Accel`` (or an ``ssapy.dynamics``
    Cartesian ``PerturbedOrbit``).

    Parameters
    ----------
    accel : ssapy.accel.Accel or ssapy.dynamics.PerturbedOrbit
    h : float
        Step [s] (maximum step for fixed methods, initial step for ``"rk78"``).
    method : {"rk8", "rk4", "rk78"}
    atol : float or array (6,)
        Adaptive only: absolute tolerance per component.
    rtol : float
        Adaptive only: relative tolerance.  Each step's error must satisfy
        ``|x7 - x8| <= atol + rtol * max(|x|, |x_new|)`` componentwise (the
        legacy RK78 rule when ``rtol == 0``).
    """

    def __init__(self, accel, h, method="rk8", atol=None, rtol=0.0):
        self.accel, self.h, self.method = accel, float(h), method
        self.atol = None if atol is None else np.broadcast_to(np.asarray(atol, float), (6,)).copy()
        self.rtol = float(rtol)
        if method == "rk78" and self.atol is None:
            raise ValueError("adaptive method needs atol")
        self.breakpoints = np.asarray(getattr(accel, "time_breakpoints", [-np.inf, np.inf]), dtype=float)
        self._bound = {}
        self._compiled = {}

    # -- models -----------------------------------------------------------------
    def __getstate__(self):
        # compiled programs and bound models are rebuilt on demand
        state = self.__dict__.copy()
        state["_bound"], state["_compiled"] = {}, {}
        return state

    def _unbound_model(self, epoch):
        from .dynamics.formulations.orbit import Cartesian, PerturbedOrbit
        from .dynamics.legacy import from_accel
        if isinstance(self.accel, PerturbedOrbit):
            if not isinstance(self.accel.elements, Cartesian) or self.accel.controls:
                raise TypeError("the engine needs Cartesian dynamics without controls")
            return self.accel
        return from_accel(self.accel, epoch)

    def check_supported(self):
        """Raise UnsupportedAccelError if the force model cannot be converted."""
        self._unbound_model(0.0)

    def model(self, t_lo, t_hi):
        """``(bound dynamics, jax rhs, parameters)`` covering GPS
        ``[t_lo, t_hi]``, cached per aligned window; model time is seconds
        since the window start."""
        from .dynamics.compile import jax_function
        from .dynamics.core import TimeSpan
        start = np.floor((t_lo - 3600.0) / BUCKET) * BUCKET
        end = max(np.ceil((t_hi + 3600.0) / BUCKET) * BUCKET, start + BUCKET)
        key = (start, end)
        if key not in self._bound:
            dyn = self._unbound_model(start).bind(TimeSpan(start, 0.0, end - start))
            if len(self._bound) > 8:
                self._bound.clear()
                self._compiled.clear()
            self._bound[key] = (dyn, jax_function(dyn, enable_x64=False), dyn.parameters())
        return self._bound[key]

    def _params(self, declared, propkws):
        out = {}
        for q in declared:
            vals = []
            for kw in propkws:
                v = kw.get(q.name, q.default)
                if v is None:
                    raise ValueError(f"parameter {q.name!r} has no default; pass it in the orbit's propkw")
                vals.append(float(v))
            out[q.name] = np.asarray(vals)
        return out

    # -- compiled programs --------------------------------------------------------
    def _alive_fn(self, epoch):
        import jax.numpy as jnp
        from .dynamics.backends import get_backend
        from .dynamics.core import TimeSpan
        from .dynamics.data.ephemeris import AnalyticMoon
        moon = AnalyticMoon().bind(TimeSpan(epoch, 0.0, 1.0))      # as the legacy moon-impact check
        xp = get_backend("jax", enable_x64=False)

        def alive_after(x, t):
            r = jnp.linalg.norm(x[:3])
            dm = jnp.linalg.norm(x[:3] - moon.position(xp, t))
            return (r > _BURNUP_RADIUS) & (dm > MOON_RADIUS) & jnp.all(jnp.isfinite(x))
        return alive_after

    def _fixed_program(self, key, f, epoch):
        import jax
        import jax.numpy as jnp
        if key in self._compiled:
            return self._compiled[key]
        step = _fixed_step(f, self.method)
        alive_after = self._alive_fn(epoch)

        def single(x0, t0, dts, idx, p):
            def body(carry, dt):
                # Time advances unconditionally (padding steps have dt = 0), so
                # under vmap it is shared by the batch and time-only data are
                # evaluated once per step rather than per orbit.
                x, t, alive = carry
                xn = step(x, t, dt, p)
                tn = t + dt
                x = jnp.where(alive, xn, x)
                alive = alive & alive_after(xn, tn)
                return (x, tn, alive), (x, alive)

            # like the legacy loop, only states after a step are checked
            _, (xs, ok) = jax.lax.scan(body, (x0, t0, jnp.asarray(True)), dts)
            xs = jnp.concatenate([x0[None], xs])
            ok = jnp.concatenate([jnp.ones(1, bool), ok])
            return xs[idx], ok[idx]

        run = jax.jit(jax.vmap(single, in_axes=(0, None, None, None, 0)))
        self._store(key, run)
        return run

    def _adaptive_program(self, key, f, epoch):
        import jax
        import jax.numpy as jnp
        if key in self._compiled:
            return self._compiled[key]
        stages = _rk_stages(f, "rk78")
        _, _, b8, b7 = _tableau("rk78")
        rtol = self.rtol
        alive_after = self._alive_fn(epoch)

        def single(x0, t0, h0, targets, p):
            # constants become jnp arrays at trace time, under the engine's x64 scope
            B8, D, atol = jnp.asarray(b8), jnp.asarray(b8 - b7), jnp.asarray(self.atol)

            def to_target(carry, target):
                x, t, h, alive = carry

                def cond(c):
                    x, t, h, alive, n = c
                    return alive & (t != target) & (n < MAX_ADAPTIVE_STEPS)

                def body(c):
                    x, t, h, alive, n = c
                    rem = target - t
                    clip = jnp.abs(h) >= jnp.abs(rem)
                    hs = jnp.where(clip, rem, h)
                    K = stages(x, t, hs, p)
                    x8 = x + hs * (B8 @ K)
                    err = jnp.abs(hs * (D @ K)) / (atol + rtol * jnp.maximum(jnp.abs(x), jnp.abs(x8)))
                    emax = jnp.max(err)
                    ok = emax <= 1.0
                    finite = jnp.isfinite(emax)
                    e = jnp.maximum(emax, 1e-15)
                    h_acc = hs * jnp.minimum(5.0, 0.9 * e ** (-1 / 8))
                    h_acc = jnp.where(clip, jnp.where(jnp.abs(h_acc) > jnp.abs(h), h_acc, h), h_acc)
                    h_rej = hs * jnp.maximum(0.1, 0.9 * e ** (-1 / 7))
                    tn = jnp.where(clip, target, t + hs)
                    x = jnp.where(ok, x8, x)
                    t = jnp.where(ok, tn, t)
                    alive = jnp.where(ok, alive & alive_after(x8, tn), alive) & finite
                    return x, t, jnp.where(ok, h_acc, h_rej), alive, n + 1

                x, t, h, alive, _ = jax.lax.while_loop(cond, body, (x, t, h, alive, 0))
                return (x, t, h, alive), (x, alive)

            direction = jnp.sign(targets[-1] - t0)
            h = jnp.where(direction == 0, h0, direction * jnp.abs(h0))
            _, (xs, ok) = jax.lax.scan(to_target, (x0, t0, h, jnp.asarray(True)), targets)
            return xs, ok

        run = jax.jit(jax.vmap(single, in_axes=(0, None, None, None, 0)))
        self._store(key, run)
        return run

    def _store(self, key, run):
        if len(self._compiled) > 32:
            self._compiled.clear()
        self._compiled[key] = run

    def _segments(self, t0, times, dyn, f):
        """Yield ``(ix, which, key, run, shared)`` per propagation direction:
        output columns ``ix`` (sorted along the direction), their rows
        ``which`` in the program output, the compiled program and its
        shared (batch-independent) arguments.  Every array argument is
        padded to a power-of-two length so the compiled program is reused
        across calls with different numbers of times or steps."""
        epoch = dyn.span.epoch
        for sel, order in ((times >= t0, 1), (times < t0, -1)):
            ix = np.nonzero(sel)[0]
            if ix.size == 0:
                continue
            ix = ix[np.argsort(order * times[ix], kind="stable")]
            stops, which = _stops(t0, times[ix], self.breakpoints)
            if self.method == "rk78":
                nb = _bucket_size(stops.size)
                key = (epoch, id(dyn), "adaptive")
                run = self._adaptive_program(key, f, epoch)
                shared = (t0 - epoch, self.h, _pad(stops, nb) - epoch)
            else:
                dts, idx = _fixed_plan(t0, stops, self.h)
                dts = np.concatenate([dts, np.zeros(_bucket_size(max(dts.size, 1)) - dts.size)])
                key = (epoch, id(dyn), "fixed")
                run = self._fixed_program(key, f, epoch)
                shared = (t0 - epoch, dts, _pad(idx, _bucket_size(idx.size)))
            yield ix, which, key, run, shared

    def _setup(self, t0, times):
        times = np.atleast_1d(np.asarray(times, dtype=float))
        dyn, f, declared = self.model(min(t0, times.min()), max(t0, times.max()))
        return times, dyn, f, declared

    # -- public -------------------------------------------------------------------
    def propagate(self, r0, v0, t0, times, propkws=None):
        """States of orbits sharing epoch ``t0`` at GPS ``times``.

        Parameters
        ----------
        r0, v0 : array (n, 3)
        t0 : float
        times : array (m,)
        propkws : list of dict, optional
            Per-orbit parameters.

        Returns
        -------
        states : (n, m, 6) ndarray
        valid : (n, m) bool ndarray -- False after impact or burn-up
        """
        r0, v0 = np.atleast_2d(r0).astype(float), np.atleast_2d(v0).astype(float)
        n = r0.shape[0]
        propkws = [dict(kw or {}) for kw in (propkws or [{}] * n)]
        times, dyn, f, declared = self._setup(t0, times)
        params = self._params(declared, propkws)
        x0 = np.concatenate([r0, v0], axis=1)
        states = np.empty((n, times.size, 6))
        valid = np.zeros((n, times.size), dtype=bool)
        for ix, which, _, run, shared in self._segments(t0, times, dyn, f):
            xs, ok = _run_chunked(run, x0, shared, params)
            states[:, ix] = xs[:, which]
            valid[:, ix] = ok[:, which]
        return states, valid

    def parameter_names(self, t0=0.0):
        """Names of the runtime parameters of the force model (``area``,
        ``CR``, ``mu_earth``, ...) -- the keys accepted in ``propkw`` and by
        :meth:`sensitivities`."""
        _, _, declared = self.model(t0, t0)
        return tuple(q.name for q in declared)

    def _sensitivity_program(self, key, run, names):
        import jax
        key = key + ("sensitivity", names)
        if key in self._compiled:
            return self._compiled[key]

        def g(z, shared, params):
            p = dict(params)
            for j, name in enumerate(names):
                p[name] = z[6 + j][None]
            xs, ok = run(z[None, :6], *shared, p)
            return xs[0], (xs[0], ok[0])

        prog = jax.jit(jax.jacfwd(g, has_aux=True))
        self._store(key, prog)
        return prog

    def sensitivities(self, r0, v0, t0, times, propkw=None, wrt=()):
        """One orbit's states and their derivatives with respect to the
        initial state and the parameters ``wrt``, by forward-mode automatic
        differentiation through the same compiled integration.

        Returns
        -------
        states : (m, 6) ndarray
        valid : (m,) bool ndarray
        jac : (m, 6, 6 + len(wrt)) ndarray
            ``d x(t) / d [x(t0), wrt...]``.
        """
        wrt = tuple(wrt)
        times, dyn, f, declared = self._setup(t0, times)
        names = [q.name for q in declared]
        unknown = [w for w in wrt if w not in names]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}; this force model has {names}")
        params = self._params(declared, [propkw or {}])
        z0 = np.concatenate([np.asarray(r0, float), np.asarray(v0, float),
                             [params[w][0] for w in wrt]])
        states = np.empty((times.size, 6))
        valid = np.zeros(times.size, dtype=bool)
        jac = np.empty((times.size, 6, z0.size))
        for ix, which, key, run, shared in self._segments(t0, times, dyn, f):
            prog = self._sensitivity_program(key, run, wrt)
            with x64():
                J, (xs, ok) = prog(z0, shared, params)
                J, xs, ok = np.asarray(J), np.asarray(xs), np.asarray(ok)
            states[ix], valid[ix], jac[ix] = xs[which], ok[which], J[which]
        return states, valid, jac

    def stm(self, r0, v0, t0, times, propkw=None):
        """State transition matrices ``d x(t) / d x(t0)`` of one orbit,
        ``(m, 6, 6)``."""
        return self.sensitivities(r0, v0, t0, times, propkw)[2]
