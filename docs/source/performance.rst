Fast defaults
=============

Several SSAPy hot paths now default to faster implementations. The original
implementations are still available as an explicit alternative, and the
public interfaces have not changed.

=====================================  ==========================================  ===============================================
Area                                   Default                                     Legacy alternative
=====================================  ==========================================  ===============================================
``RK4/RK8/RK78/SciPyPropagator``      compiled JAX engine (``backend="auto"``)    ``backend="legacy"``
Sun / Moon / planet positions,         Chebyshev tables evaluated in NumPy         ``method="jplephem"`` or
Moon orientation                       (``method="chebyshev"``)                    ``SSAPY_EPHEMERIS_METHOD=jplephem``
``EmceeSampler``                       vectorised walkers (``vectorize=None``)     ``vectorize=False``
LM optimisers                          batched finite-difference Jacobian          (no switch; identical results)
=====================================  ==========================================  ===============================================

Propagation engine
------------------

:class:`~ssapy.propagator.RK4Propagator`,
:class:`~ssapy.propagator.RK8Propagator`,
:class:`~ssapy.propagator.RK78Propagator` and
:class:`~ssapy.propagator.SciPyPropagator` accept
``backend="auto" | "jax" | "legacy"``. With ``"auto"`` the propagator runs on
:mod:`ssapy.fast_propagation` when all of the following hold:

* the force model converts to :mod:`ssapy.dynamics`
  (:func:`ssapy.dynamics.legacy.from_accel` covers every built-in ``Accel``);
* for ``SciPyPropagator``: ``method`` is RK45, DOP853 or RK23, and the only
  other ``ode_kwargs`` are ``rtol``, ``atol`` and ``first_step``;
* the job is large enough to repay compilation:
  ``n_orbits * time_span / step >= fast_propagation.AUTO_MIN_STEPS``.

In every other case, the original code runs. ``backend="jax"`` forces the
engine and raises an error if it cannot be used. ``backend="legacy"`` never uses it.
:class:`~ssapy.propagator.LeapfrogPropagator` and the analytic propagators
are unchanged.

What the engine does:

* **Same integrators.** It uses the legacy RK4 and RK8 tableaux and the
  legacy RK7(8) step control. ``SciPyPropagator`` requests run on the
  adaptive RK7(8) with SciPy's mixed tolerance
  ``atol + rtol * |x|``. The tolerances are tightened by a factor of 30, so
  the result is at least as accurate as SciPy at the same nominal settings.
* **No interpolation.** Steps land exactly on every requested time and on
  maneuver breakpoints (``AccelConstNTW`` time windows).
* **Same termination.** Atmospheric burn-up and Moon impact stop the
  propagation, and are reported through the validity mask as in the legacy
  code.
* **Per-orbit parameters.** ``Orbit.propkw`` values such as ``area``,
  ``mass``, ``CR`` and ``CD`` are passed in as runtime parameters, so orbits
  with different values share one compiled program.
* **Parallel batches.** Many orbits are propagated in vmapped chunks across
  CPU threads. Set ``SSAPY_PROPAGATION_THREADS`` to limit the number of threads.
* **State transition matrices and parameter sensitivities.**
  ``prop.stm(orbit, times)`` returns ``d x(t) / d x(t0)`` with shape
  ``(m, 6, 6)``. ``prop.sensitivities(orbit, times, wrt=("area", "CR"))``
  also returns the states and the derivatives with respect to force-model
  parameters, shape ``(m, 6, 6 + len(wrt))``. ``prop.parameter_names()``
  lists the valid names, for example ``area``, ``mass``, ``CR``, ``CD`` and
  ``mu_earth``. Both are computed by forward-mode automatic differentiation
  through the same integration.
* **Float64 without global side effects.** The engine enables
  ``jax_enable_x64`` only inside its own calls, so using these propagators
  does not change the JAX configuration of the calling program. The
  explicit JAX entry points of :mod:`ssapy.dynamics` (``dyn.jax()``,
  ``get_backend("jax")``) do enable it for the process, because their
  results are used in your own JAX code. Pass ``enable_x64=False`` to opt
  out.

Typical numbers (8x8 Earth gravity, Sun and Moon; single CPU workstation):

============================================  ==============  ===========================
Case                                          Legacy          Engine (compiled / first)
============================================  ==============  ===========================
RK8, h=20 s, 1 LEO orbit, 1 day               5.2 s           0.13 s / ~1.5-3.5 s
RK8, 1000 orbits, 1 day                       ~90 min (est.)  14 ms per orbit
RK78, 100 orbits, 3 days                      ~236 s          2.2 s
SciPy DOP853, 100 orbits, 3 days              ~63 s           1.8 s
============================================  ==============  ===========================

Engine and legacy results agree to well under a millimetre for fixed-step
RK8. This is measured against legacy with Earth orientation computed
exactly. The legacy default reuses Earth orientation for an hour, which on
its own contributes millimetres.

Caveats:

* The first call for a new time window compiles, which takes a few seconds.
  Bound models are cached per 32-day window (``fast_propagation.BUCKET``)
  and per propagator instance, so reuse the propagator object. Step and
  output-time counts are padded to powers of two, so changing the number of
  output times does not recompile. A longer span recompiles only when it
  crosses into the next power of two.
* The compiled engine is dropped when a propagator is pickled and rebuilt
  on first use. Note that many legacy force models (drag, third bodies,
  harmonics) do not pickle in the first place.
* The engine is built from the force model on first use. Do not modify an
  ``Accel`` after its propagator has run. Make a new propagator instead.
* Under ``"auto"``, small jobs stay on the legacy code, so the backend can
  differ between two calls. Pin ``backend`` if you need bit-for-bit
  reproducibility across job sizes.
* Custom ``Accel`` subclasses that are not convertible fall back to the
  legacy code automatically. To use the engine, write the force once as an
  :mod:`ssapy.dynamics` ``Force`` (see :doc:`dynamics`) and wrap it in
  :class:`~ssapy.dynamics.ForceAccel`.

Ephemerides
-----------

:class:`~ssapy.body.MoonPosition`, :class:`~ssapy.body.SunPosition`,
:class:`~ssapy.body.PlanetPosition` and :class:`~ssapy.body.MoonOrientation`
evaluate the JPL Chebyshev records directly with vectorised NumPy. This is
about 9 times faster per scalar call, and faster still for arrays of times.
The results match ``jplephem`` to 2e-7 m (Moon), 1e-4 m (Sun) and 1e-16
(orientation). Outside the shipped coverage the code falls back to
``jplephem``.

Orbit determination
-------------------

:class:`~ssapy.rvsampler.RVProbability` evaluates all walkers at once
(``lnprob_many``) when its propagator and observations allow it.
:class:`~ssapy.rvsampler.EmceeSampler` uses this automatically
(``vectorize=None``). Results are bitwise identical to the per-walker loop
and roughly 15 times faster in a typical fit. The LM optimisers build their
finite-difference Jacobians in one batched propagation.

:class:`~ssapy.rvsampler.LeastSquaresOptimizer` gets its Jacobian from the
engine when the propagator runs there (same size rule as
``backend="auto"``). The process has three steps:

1. One sensitivity propagation differentiates the trajectory exactly with
   respect to the initial state and to any fitted ``propkw`` parameters
   (``orbitattr``, including ``log10`` ones).
2. :meth:`~ssapy.propagator.RK8Propagator.linearize` replays that
   propagation to first order.
3. Only the cheap observation model is finite-differenced on top of the
   replay.

Pass ``jac=`` to ``optimize`` to override this. In a 12-hour GEO arc fit
of state plus area, the result was about 100 times closer to truth than
with SciPy's finite differences (noise-free data). It was also slightly
faster once compiled: 0.07 s against 0.11 s on the engine, and 6.3 s on
the legacy loop. The covariance (``result.covar``) uses the same Jacobian.
