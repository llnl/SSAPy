Differentiable dynamics (``ssapy.dynamics``)
=============================================

``ssapy.dynamics`` provides equations of motion as plain
functions for three backends. Each model is written once:

* **NumPy**: always available; the reference, checked against SSAPy's legacy
  ``Accel`` classes.
* **JAX** (installed with SSAPy): ``jit``, ``vmap``, ``grad`` and
  ``jacfwd`` work through the dynamics and through JAX integrators such as
  diffrax. That gives state transition matrices, parameter sensitivities and
  batched Monte Carlo.
* **CasADi** (``pip install 'llnl-ssapy[casadi]'``): a ``casadi.Function``
  with exact first and second derivatives, ready for CasADi-based
  trajectory optimisers.

SSAPy deliberately provides **dynamics, not integrators**. You hand the
functions to the integrator or optimiser you want (see `Integrating`_).
SSAPy's existing propagators remain available, and can use the new force
models through :class:`~ssapy.dynamics.ForceAccel`.
By default these propagators also run on a compiled JAX engine built on
these models whenever that is possible (see :doc:`performance`).

.. code-block:: python

    import ssapy.dynamics as sd
    from ssapy.dynamics.forces import SphericalHarmonics, ThirdBody, ControlAcceleration

    span = sd.TimeSpan(epoch=1.4e9, start=0.0, end=7 * 86400.0)   # GPS epoch, seconds
    dyn = sd.PerturbedOrbit([SphericalHarmonics("EGM84", 8), ThirdBody("sun"),
                             ThirdBody("moon"), ControlAcceleration("rtn")]).bind(span)

    f = dyn.numpy()     # f(t, x, u=None, params=None) -> xdot
    g = dyn.jax()       # same signature, traceable
    F = dyn.casadi()    # casadi.Function: (t, x[6], u[3]) -> xdot[6]

Model time ``t`` is seconds since ``span.epoch``, or scaled time for
:class:`~ssapy.dynamics.Scaled` (``dyn.time_unit`` seconds per unit). Using
epoch-relative time keeps float64 precision everywhere.


Design
------

Components
^^^^^^^^^^

Force models, data sources, formulations and wrappers are all
:class:`~ssapy.dynamics.Component` objects. A component declares:

* its runtime :class:`~ssapy.dynamics.Parameter` objects. Parameters with the
  same name are one shared quantity: ``mass`` is shared between drag and
  radiation pressure, and conflicting defaults raise an error;
* whether it is ``smooth`` (C\ :sup:`2` over its intended domain);
* which ``backends`` can evaluate it;
* which attributes hold sub-components, in ``component_attrs``. This single
  declaration drives ``walk()``, ``parameters()`` and ``bind()``. A
  component that holds an undeclared sub-component raises when bound, so
  nothing is silently left unbound.

Properties of a composite are derived from its parts.
``dyn.nonsmooth_components()`` lists the pieces that keep a model from being
optimiser-friendly, and ``dyn.assert_smooth()`` raises naming them.

Parameters
^^^^^^^^^^

Physical constants that someone may want to tune, estimate or differentiate
are runtime parameters with defaults, not fixed floats:

* ``mu_<body>`` is a body's GM: ``mu_earth`` for the default central body
  (``PerturbedOrbit(central="earth")``), and ``mu_moon``, ``mu_sun``... for
  third bodies. A body's harmonic expansion reads the same parameter, so
  changing ``mu_earth`` scales the central and harmonic terms together, and
  derivatives are complete. At the default value the harmonics equal the
  coefficient model's own GM, as in SSAPy;
* ``mass_ratio`` is the CR3BP / BCR4BP mass ratio;
* ``n`` is the CW mean motion;
* ``sun_mass`` and ``sun_phase`` belong to BCR4BP;
* ``CR``, ``CD``, ``area`` and ``mass`` belong to the non-gravitational
  forces.

Every compiled function falls back to the defaults. The NumPy and JAX
functions take ``params={...}`` overrides, which also works with
``jax.grad``. ``dyn.casadi(free=(...), params={...})`` makes the listed
parameters inputs and fixes the rest at ``params`` or their defaults.
Parameters without a default (e.g. ``mass``) must be listed or given.
:class:`~ssapy.dynamics.FixedParameters` bakes values into the model
itself, for every backend.

``PerturbedOrbit(forces, central=None)`` has no central term or GM
parameter: the right-hand side is the perturbing acceleration only
(Cartesian elements).

Binding to a time span
^^^^^^^^^^^^^^^^^^^^^^

Components that need tabulated time-dependent data (JPL ephemerides, Earth
and Moon orientation) are only specifications until
``bind(TimeSpan(...))`` is called. Binding loads the data **for that span
only**. The span means the same thing for every backend.

How a data source represents its data is chosen on the data source itself:

* ``Exact()`` keeps the kernel's own Chebyshev segments. It matches the
  legacy evaluation to rounding, but is only C\ :sup:`1` at segment joins.
* ``Smooth(tol)`` re-fits the data over the span with as few pieces of as
  high a degree as needed to meet ``tol``. Over 30 days the Moon fits one
  polynomial to under 1 mm. The result is smooth and compact as CasADi code.

.. code-block:: python

    from ssapy.dynamics.data import SpkBody, Smooth
    ThirdBody(SpkBody("moon", fit=Smooth(tol=1e-3)))

This is how CasADi graphs avoid the table-size problem: they never contain
more ephemeris than the problem's time window needs. JAX handles long spans
with exact segments without difficulty.

Fitted data are only valid inside the span. NumPy evaluation and
:class:`~ssapy.dynamics.ForceAccel` raise ``ValueError`` outside it. JAX and CasADi traces cannot raise, so keep their times inside the span
yourself, for example by bounding the phase times of an optimal control
problem.

Exact and smooth variants
^^^^^^^^^^^^^^^^^^^^^^^^^

Models whose legacy behaviour is non-smooth come in two explicit variants.

================================  ==================================  ===========================================
Physics                           Exact (reproduces SSAPy)            Smooth (for optimisation)
================================  ==================================  ===========================================
Earth shadow (SRP)                ``CylindricalShadow``               ``SmoothCylindricalShadow(width)``
Atmosphere (drag)                 ``HarrisPriester``                  ``HarrisPriesterSmooth`` (C\ :sup:`2` spline)
Ephemerides, Moon orientation     ``fit=Exact()``                     ``fit=Smooth(tol)``
Scheduled burns                   ``ScheduledAcceleration(...)``      ``ScheduledAcceleration(..., ramp=s)``
Thrust magnitude (``WithMass``)   ``smoothing=0``                     ``smoothing=eps``
================================  ==================================  ===========================================

Both variants can be differentiated almost everywhere. Smoothness matters
for NLP solvers. It also matters for adaptive integrators: a smooth shadow
of ``width`` metres is crossed in ``width / v`` seconds (under a second in
LEO for the default 5 km), so limit the step size (``max_step`` in SciPy,
``dtmax`` in diffrax) or widen the edge. Otherwise the integrator can step
over the transition.

Traced code cannot raise exceptions: below 100 km, ``HarrisPriester``
extrapolates instead of raising as the C++ model does. Detect burn-up
with an integrator event (see `Integrating`_).

Formulation families
^^^^^^^^^^^^^^^^^^^^

Every formulation implements :class:`~ssapy.dynamics.Dynamics`: ``states``
and ``controls`` (named, with physical dimensions), ``rhs(xp, t, x, u, p)``
(``x`` the state, ``u`` the controls, ``p`` the parameter values).

==============================  ==============================================================
Family                          Classes
==============================  ==============================================================
Perturbed orbit                 ``PerturbedOrbit(forces, elements=Cartesian() | ModifiedEquinoctial())``
Cislunar (synodic, nondim.)     ``CR3BP``, ``CR3BPHamiltonian``, ``BCR4BP``; ``synodic_from_inertial``
Relative motion                 ``ClohessyWiltshire``, ``RelativeTwoBodyLVLH``, ``RelativePerturbed``
Hamiltonian (EOM by AD)         ``HamiltonianSystem`` base class
Wrappers                        ``Scaled``, ``FixedParameters``, ``WithMass``
==============================  ==============================================================

**Adding formulations.**

* A new element set (equinoctial, Kustaanheimo-Stiefel, Delaunay...) is an
  :class:`~ssapy.dynamics.ElementSet` with ``to_rv``, ``from_rv`` and
  ``rates``. Every force works with it.
* A self-contained model subclasses :class:`~ssapy.dynamics.Dynamics`.
* A canonical formulation subclasses
  :class:`~ssapy.dynamics.HamiltonianSystem` and writes only ``H(t, q, p)``.
  JAX or CasADi derive the equations of motion, and the Hamiltonian stays a
  first-class quantity for reachability and conservation analysis.
* A model that only makes sense on some backends sets ``backends``.
  Compilers then raise :class:`~ssapy.dynamics.UnsupportedBackendError`.

Wrappers do not forward model-specific helpers. Call ``wrapper.inner.to_rv``
so units are unambiguous.

**Adding forces** means subclassing
:class:`~ssapy.dynamics.forces.Force` and writing ``accel(xp, t, r, v, ctx)``
against the backend namespace. The namespace uses NumPy names: ``stack``,
``concatenate``, ``where``, ``dot``, ``cross``, ``norm``, ``matmul``,
``clip``, ``take``. Rules:

* use ``xp.where`` instead of ``if`` on values;
* build new vectors rather than assigning into them;
* keep constants as NumPy arrays;
* list sub-components in ``component_attrs``.

Heavy kernels may specialise per backend with the
:func:`~ssapy.dynamics.kernel` decorator. For example,
:class:`~ssapy.dynamics.forces.SphericalHarmonics` registers SSAPy's C++
routine for NumPy and a vectorised scan for JAX. CasADi uses the generic
unrolled recursion.

Add every new component to the edge-case registry in
``tests/test_dynamics_backends.py``. It evaluates components at boundaries
(shadow edges, table heights, segment joins, span ends) on all backends.


Integrating
-----------

The NumPy function has SciPy's signature:

.. code-block:: python

    from scipy.integrate import solve_ivp
    from ssapy.constants import EARTH_RADIUS
    f = dyn.numpy()

    def impact(t, x, *args):                       # write events for your formulation
        return np.linalg.norm(x[:3]) - EARTH_RADIUS
    impact.terminal, impact.direction = True, -1

    sol = solve_ivp(f, (0, T), x0, method="DOP853", rtol=1e-10, atol=1e-6,
                    events=[impact], args=(u, params), dense_output=True)

The JAX function plugs into diffrax:

.. code-block:: python

    import diffrax, jax
    g = dyn.jax()
    term = diffrax.ODETerm(lambda t, y, p: g(t, y, None, p))

    def solve(x0, params=None, **kw):
        return diffrax.diffeqsolve(term, diffrax.Dopri8(), 0.0, T, 30.0, x0, args=params,
                                   stepsize_controller=diffrax.PIDController(rtol=1e-12, atol=1e-6),
                                   max_steps=100_000, **kw)

    final = solve(x0).ys[-1]
    stm = jax.jacrev(lambda x: solve(x).ys[-1])(x0)                    # reverse mode: default adjoint
    stm = jax.jacfwd(lambda x: solve(x, adjoint=diffrax.ForwardMode()).ys[-1])(x0)   # forward mode
    dx_dmu = jax.grad(lambda m: solve(x0, {"mu_earth": m}).ys[-1, 0])(3.986004418e14)

    event = diffrax.Event(lambda t, y, args, **kw: jax.numpy.linalg.norm(y[:3]) - EARTH_RADIUS)

Every formulation integrates the same way: equinoctial elements, CR3BP,
relative motion, ``Scaled`` or ``WithMass`` models. Events such as impact or
burn-up are a few lines for your formulation and integrator, as above.


Optimal control (CasADi)
------------------------

Wrap the dynamics with :class:`~ssapy.dynamics.Scaled` for O(1) variables,
check smoothness, choose which parameters are decision variables, and call
the CasADi function with the optimiser's symbols:

.. code-block:: python

    dyn = sd.Scaled(orbit, length=DU, time=TU).bind(span)
    dyn.assert_smooth()
    eom = dyn.casadi()                                   # (t, x, u) -> xdot, parameters at defaults
    xdot = eom(t_mx, x_mx, u_mx)                         # the optimiser's own MX symbols
    eom_cr = dyn.casadi(free=("CR",))                    # (t, x, u, CR) -> xdot, CR optimisable

The function is a plain ``casadi.Function`` with named inputs and exact
derivatives, so any CasADi-based transcription (collocation, multiple
shooting, ``casadi.Opti``) can use it in the same process.

To hand the model to another process, export the function and its metadata
together, so they always describe the same interface:

.. code-block:: python

    F = sd.export_casadi(dyn, "eom.casadi", free=("CR",))
    # eom.casadi      -> casadi.Function.load("eom.casadi")
    # eom.casadi.json -> inputs, free/fixed parameters, states, units, span, smoothness

To generate C code, include the Jacobian of the Jacobian. IPOPT's exact
Hessian needs it when the function is loaded with ``casadi.external``:

.. code-block:: python

    cg = casadi.CodeGenerator("eom.c")
    cg.add(F); cg.add(F.jacobian()); cg.add(F.jacobian().jacobian())
    cg.generate()      # gcc -O2 -fPIC -shared eom.c -o eom.so; casadi.external("dynamics", "eom.so")


The legacy API
--------------

The legacy ``Accel`` classes and propagators are unchanged, and remain the
fast C++ path. :class:`~ssapy.dynamics.ForceAccel` wraps new forces as a
legacy ``Accel``, so ``ssapy.rv`` with ``RK8Propagator`` or
``SciPyPropagator`` can use them. The test suite (``tests/test_dynamics_*.py``)
checks each new model against its legacy counterpart, and checks JAX and
CasADi against NumPy.
