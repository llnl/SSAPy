"""Core protocol of :mod:`ssapy.dynamics`.

Three ideas carry the whole package:

**Components.**  Forces, data sources, formulations and wrappers are all
:class:`Component` objects.  A component declares the runtime
:class:`Parameter` objects it reads, whether it is *smooth* (continuously
differentiable to second order everywhere it is meant to be used, which is
what a gradient-based optimiser needs), and which backends can evaluate it.
Properties of a composite are derived from its children, so
``dyn.nonsmooth_components()`` names exactly the pieces that prevent a model
from being used in an NLP.

**Binding to a time span.**  Components that need time-dependent tabulated
data (ephemerides, Earth orientation) are specifications until they are bound
to a :class:`TimeSpan` with :meth:`Component.bind`.  Binding loads the data
for that span only, in the representation the data source was configured
with (exact segments or a smooth fit to a tolerance).  That is how the
CasADi table-size problem is avoided without backend-specific options: the
time span is a property of the dynamics, the accuracy/smoothness choice is a
property of each data source.

**Dynamics.**  Every equation-of-motion formulation implements
:meth:`Dynamics.rhs` ``(xp, t, x, u, p) -> xdot`` where ``t`` is seconds since
the span epoch, ``x`` the state vector, ``u`` the control vector, ``p`` a dict
of parameter values.  Compilers in :mod:`ssapy.dynamics.compile` turn any
bound dynamics into NumPy, JAX or CasADi functions.
"""

import copy
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Dim", "Variable", "Parameter", "TimeSpan", "Component", "Dynamics", "kernel",
    "NotBoundError", "UnsupportedBackendError", "NonSmoothError",
]


def kernel(backend):
    """Decorator registering a method as the ``backend``-specific kernel of a
    component (``"numpy"``, ``"jax"`` or ``"casadi"``).  The component calls
    ``self.kernel(xp)`` and falls back to its backend-generic code when that
    returns None::

        class MyForce(Force):
            def accel(self, xp, t, r, v, ctx):
                k = self.kernel(xp)
                return k(r) if k is not None else generic(xp, r)

            @kernel("jax")
            def _accel_jax(self, r):
                ...
    """
    def deco(fn):
        fn._ssapy_kernel_backend = backend
        return fn
    return deco


class NotBoundError(RuntimeError):
    """A component needing time-dependent data was evaluated before bind()."""


class UnsupportedBackendError(NotImplementedError):
    """A component cannot be evaluated with the requested backend."""


class NonSmoothError(ValueError):
    """Dynamics with non-smooth components were used where smoothness is required."""


@dataclass(frozen=True)
class Dim:
    """Physical dimension as exponents of length, time and mass."""
    L: int = 0
    T: int = 0
    M: int = 0

    def scale(self, length, time, mass=1.0):
        return float(length) ** self.L * float(time) ** self.T * float(mass) ** self.M

    def __mul__(self, other):
        return Dim(self.L + other.L, self.T + other.T, self.M + other.M)

    def __truediv__(self, other):
        return Dim(self.L - other.L, self.T - other.T, self.M - other.M)


Dim.NONE = Dim()
Dim.LENGTH = Dim(1, 0, 0)
Dim.TIME = Dim(0, 1, 0)
Dim.MASS = Dim(0, 0, 1)
Dim.VELOCITY = Dim(1, -1, 0)
Dim.ACCELERATION = Dim(1, -2, 0)
Dim.FORCE = Dim(1, -2, 1)
Dim.AREA = Dim(2, 0, 0)
Dim.GM = Dim(3, -2, 0)


@dataclass(frozen=True)
class Variable:
    """A named scalar state or control with its physical dimension."""
    name: str
    dim: Dim = Dim.NONE
    description: str = ""


@dataclass(frozen=True)
class Parameter:
    """A named runtime parameter.  ``default=None`` means it must be given."""
    name: str
    default: object = None
    dim: Dim = Dim.NONE
    description: str = ""


@dataclass(frozen=True)
class TimeSpan:
    """Time domain of a bound model.

    Parameters
    ----------
    epoch : float or astropy.time.Time
        Reference epoch, GPS seconds.  Model time ``t`` is seconds since it.
    start, end : float
        Validity window in seconds since ``epoch``.  Data-backed components
        load and fit data over this window only.
    """
    epoch: float
    start: float
    end: float

    def __post_init__(self):
        from astropy.time import Time
        epoch = self.epoch.gps if isinstance(self.epoch, Time) else float(self.epoch)
        object.__setattr__(self, "epoch", epoch)
        object.__setattr__(self, "start", float(self.start))
        object.__setattr__(self, "end", float(self.end))
        if not self.end > self.start:
            raise ValueError("TimeSpan end must be after start")

    @classmethod
    def from_gps(cls, t0, t1, epoch=None):
        """Span covering absolute GPS times ``[t0, t1]``, epoch ``t0`` by default."""
        epoch = t0 if epoch is None else epoch
        return cls(epoch, t0 - epoch, t1 - epoch)

    @property
    def duration(self):
        return self.end - self.start

    def gps(self, t):
        """Absolute GPS seconds of model time ``t``."""
        return self.epoch + t

    def contains(self, t):
        t = np.asarray(t)
        return (t >= self.start) & (t <= self.end)

    def padded(self, pad):
        return TimeSpan(self.epoch, self.start - pad, self.end + pad)


class Component:
    """Base class of every model piece.

    Subclasses set the class attributes below and override
    :meth:`children` (sub-components), :meth:`own_parameters` and, for
    data-backed components, :meth:`_bind`.
    """

    #: Smooth (C^2) in all inputs over the intended domain.
    smooth = True
    #: Backends able to evaluate this component.
    backends = frozenset({"numpy", "jax", "casadi"})
    #: Needs bind() with a TimeSpan before evaluation.
    needs_span = False
    #: Names of attributes holding sub-components (a component, or a list or
    #: tuple of components).  This single declaration drives
    #: :meth:`children`, :meth:`walk` and :meth:`bind`.
    component_attrs = ()

    _span = None
    _kernel_registry = {}

    # -- structure ------------------------------------------------------------
    def children(self):
        """Sub-components, from :attr:`component_attrs`."""
        out = []
        for name in self.component_attrs:
            val = getattr(self, name)
            if isinstance(val, Component):
                out.append(val)
            elif isinstance(val, (list, tuple)):
                out.extend(val)
        return tuple(out)

    # -- per-backend kernels ------------------------------------------------
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        registry = {}
        for base in reversed(cls.__mro__[1:]):
            registry.update(getattr(base, "_kernel_registry", {}))
        for attr in vars(cls).values():
            backend = getattr(attr, "_ssapy_kernel_backend", None)
            if backend is not None:
                registry[backend] = attr.__name__
        cls._kernel_registry = registry

    def kernel(self, xp):
        """The method registered with :func:`kernel` for ``xp``'s backend,
        bound to this instance, or None (use the backend-generic code)."""
        name = self._kernel_registry.get(xp.name)
        return None if name is None else getattr(self, name)

    def own_parameters(self):
        return ()

    def walk(self):
        """This component and all descendants, depth first."""
        yield self
        for c in self.children():
            yield from c.walk()

    def parameters(self):
        """Runtime parameters of this component and its children, merged by
        name (the same name means the same quantity, e.g. ``mass``)."""
        out = {}
        for c in self.walk():
            for p in c.own_parameters():
                if p.name in out and out[p.name] != p:
                    prev = out[p.name]
                    if prev.dim != p.dim:
                        raise ValueError(f"parameter {p.name!r} declared with two dimensions")
                    if prev.default is not None and p.default is not None and prev.default != p.default:
                        raise ValueError(
                            f"parameter {p.name!r} has conflicting defaults {prev.default} and {p.default}; "
                            "it is one shared quantity -- give the default once or pass it at call time")
                    if prev.default is None:
                        out[p.name] = p
                else:
                    out.setdefault(p.name, p)
        return tuple(out.values())

    # -- capabilities -------------------------------------------------------
    def supported_backends(self):
        out = set(self.backends)
        for c in self.walk():
            out &= set(c.backends)
        return frozenset(out)

    def is_smooth(self):
        return all(c.smooth for c in self.walk())

    def nonsmooth_components(self):
        return [c for c in self.walk() if not c.smooth]

    def assert_smooth(self):
        """Raise :class:`NonSmoothError` naming non-smooth components."""
        bad = self.nonsmooth_components()
        if bad:
            names = ", ".join(sorted({repr(c) for c in bad}))
            raise NonSmoothError(
                f"not smooth: {names}. Use the smooth variants (see each class's docs) for optimisation.")

    def check_backend(self, xp):
        name = xp if isinstance(xp, str) else xp.name
        for c in self.walk():
            if name not in c.backends:
                raise UnsupportedBackendError(f"{c!r} cannot be evaluated with the {name} backend")

    # -- binding ----------------------------------------------------------------
    def data_span(self):
        """Intersection of the spans of bound data components (None if none)."""
        lo, hi, epoch = -np.inf, np.inf, None
        for comp in self.walk():
            if comp.needs_span and comp._span is not None:
                lo, hi, epoch = max(lo, comp._span.start), min(hi, comp._span.end), comp._span.epoch
        return None if epoch is None else (lo, hi)

    #: Slack [s] allowed outside the bound span (rounding of scaled times).
    TIME_TOLERANCE = 1e-6

    def time_bounds(self):
        """``(lo, hi)`` model seconds accepted by :meth:`check_time`, or None."""
        span = self.data_span()
        if span is None:
            return None
        return span[0] - self.TIME_TOLERANCE, span[1] + self.TIME_TOLERANCE

    def check_time(self, t, scale=1.0, bounds=None):
        """Raise ValueError if model time(s) ``t * scale`` fall outside the
        bound data span (fitted data extrapolate badly outside it).  Pass
        precomputed ``bounds`` (from :meth:`time_bounds`) in hot loops."""
        bounds = self.time_bounds() if bounds is None else bounds
        if bounds is None:
            return
        tt = np.atleast_1d(np.asarray(t, dtype=float)) * scale
        if np.any(tt < bounds[0]) or np.any(tt > bounds[1]):
            raise ValueError(
                f"model time {tt.min():.6g}..{tt.max():.6g} s is outside the bound span "
                f"[{bounds[0] + self.TIME_TOLERANCE:.6g}, {bounds[1] - self.TIME_TOLERANCE:.6g}] s; "
                "bind() to a TimeSpan that covers it")

    def requires_span(self):
        return any(c.needs_span for c in self.walk())

    @property
    def span(self):
        return self._span

    @property
    def is_bound(self):
        return all((not c.needs_span) or c._span is not None for c in self.walk())

    def bind(self, span):
        """Return a copy bound to ``span`` (a :class:`TimeSpan`), with all
        time-dependent data loaded for it.  The original is not modified."""
        if not isinstance(span, TimeSpan):
            raise TypeError("bind() needs a TimeSpan")
        self._check_declared()
        new = copy.copy(self)
        for name in self.component_attrs:
            val = getattr(new, name)
            if isinstance(val, Component):
                setattr(new, name, val.bind(span))
            elif isinstance(val, (list, tuple)):
                setattr(new, name, type(val)(v.bind(span) for v in val))
        new._span = span
        new._bind(span)
        return new

    def _check_declared(self):
        """Guard against sub-components that would silently not be bound."""
        for key, val in vars(self).items():
            held = val if isinstance(val, (list, tuple)) else (val,)
            if any(isinstance(v, Component) for v in held) and key not in self.component_attrs:
                raise TypeError(f"{type(self).__name__}.{key} holds components but is not listed in "
                                f"component_attrs; add it so bind() and walk() see it")

    def _bind(self, span):
        """Load data for ``span`` (override in data-backed components)."""

    def _require_bound(self):
        if self.needs_span and self._span is None:
            raise NotBoundError(f"{self!r} needs a TimeSpan (its data window, or at least the epoch): "
                                "call .bind(TimeSpan(...)) first")

    def __repr__(self):
        return type(self).__name__ + "()"


class Dynamics(Component):
    """An equation-of-motion formulation ``xdot = f(t, x, u, p)``.

    Subclasses define :attr:`states` and :attr:`controls` (tuples of
    :class:`Variable`) and implement :meth:`rhs`.
    """

    states = ()
    controls = ()

    @property
    def nx(self):
        return len(self.states)

    @property
    def nu(self):
        return len(self.controls)

    @property
    def state_names(self):
        return tuple(v.name for v in self.states)

    @property
    def control_names(self):
        return tuple(v.name for v in self.controls)

    #: Seconds per unit of this dynamics' time argument (``Scaled`` changes it).
    time_unit = 1.0

    def rhs(self, xp, t, x, u, p):
        """Time derivative of the state.

        Parameters
        ----------
        xp : Backend
        t : backend scalar, seconds since the span epoch
        x : backend vector, length ``nx``
        u : backend vector, length ``nu`` (empty vector if ``nu == 0``)
        p : dict mapping parameter names to backend scalars
        """
        raise NotImplementedError

    # convenience front-ends (see ssapy.dynamics.compile)
    def numpy(self):
        from .compile import numpy_function
        return numpy_function(self)

    def jax(self, enable_x64=True):
        from .compile import jax_function
        return jax_function(self, enable_x64=enable_x64)

    def casadi(self, sym="SX", name="dynamics", free=(), params=None):
        from .compile import casadi_function
        return casadi_function(self, sym=sym, name=name, free=free, params=params)


@dataclass
class _Context:
    """What a force sees while evaluating: parameters and named controls."""
    p: dict = field(default_factory=dict)
    u: dict = field(default_factory=dict)
