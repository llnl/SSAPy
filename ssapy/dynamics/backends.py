"""Array backends for :mod:`ssapy.dynamics`.

Every force model and formulation in :mod:`ssapy.dynamics` is written once,
against the small namespace defined here, and evaluated with NumPy, JAX or
CasADi.  Model code receives a backend object ``xp`` and must only use:

* Python arithmetic and comparison operators on backend values,
* indexing ``x[i]`` and slicing ``x[i:j]`` of vectors,
* the methods of :class:`Backend`.

Rules that keep code traceable by JAX and CasADi:

* no Python ``if``/``while`` on values derived from inputs -- use
  :meth:`Backend.where`;
* no in-place assignment into arrays -- build new vectors with
  :meth:`Backend.vector` / :meth:`Backend.concat`;
* constants (tables, coefficients) are NumPy arrays captured at build time.

JAX (a core dependency) and CasADi (optional) are only imported when their
backend is requested.
"""

import numpy as np

__all__ = ["Backend", "NumpyBackend", "JaxBackend", "CasadiBackend", "get_backend", "BackendUnavailableError"]


class BackendUnavailableError(ImportError):
    """An optional backend package (jax or casadi) is not installed."""


_UNARY = ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
          "exp", "log", "sqrt", "floor", "abs", "sign")


class Backend:
    """Namespace of operations available to model code.

    Subclasses provide the unary functions listed in ``_UNARY`` as attributes
    plus the methods below.
    """

    #: Short backend name: ``"numpy"``, ``"jax"`` or ``"casadi"``.
    name = None
    #: True if values are symbolic (expressions rather than numbers).
    symbolic = False

    # -- construction -------------------------------------------------------
    def stack(self, items):
        """Stack scalars into a 1-D vector."""
        raise NotImplementedError

    def concatenate(self, parts):
        """Concatenate vectors (and scalars) into one vector."""
        raise NotImplementedError

    def zeros(self, n):
        return self.stack([0.0] * n)

    def matrix(self, rows):
        """Build a matrix from a nested list of scalars (row-major)."""
        raise NotImplementedError

    def length(self, v):
        """Number of elements of a vector."""
        raise NotImplementedError

    # -- linear algebra -----------------------------------------------------
    def dot(self, a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def cross(self, a, b):
        return self.stack([a[1] * b[2] - a[2] * b[1],
                           a[2] * b[0] - a[0] * b[2],
                           a[0] * b[1] - a[1] * b[0]])

    def norm(self, a):
        return self.sqrt(self.dot(a, a))

    def matmul(self, A, b):
        """Matrix times vector (or matrix)."""
        raise NotImplementedError

    def transpose(self, A):
        raise NotImplementedError

    def sum(self, v):
        raise NotImplementedError

    # -- elementwise ------------------------------------------------------
    def arctan2(self, y, x):
        raise NotImplementedError

    def where(self, cond, a, b):
        """Elementwise select. Both branches are always evaluated.

        For JAX, guard both branches against NaN/inf (the "double where"
        pattern) when one branch is singular where it is not selected, or the
        gradient will be NaN.
        """
        raise NotImplementedError

    def minimum(self, a, b):
        return self.where(a < b, a, b)

    def maximum(self, a, b):
        return self.where(a > b, a, b)

    def clip(self, x, lo, hi):
        return self.minimum(self.maximum(x, lo), hi)

    # -- tables ---------------------------------------------------------------
    def take(self, table, index):
        """Row ``index`` (a backend scalar holding an integer value) of a
        constant 2-D NumPy ``table``, as a vector.  ``index`` must already be
        clipped to ``[0, len(table) - 1]``."""
        raise NotImplementedError

    # -- differentiation ------------------------------------------------------
    def grad(self, fn, argnum=0):
        """Return a function computing the gradient of scalar ``fn`` with
        respect to its vector argument ``argnum``.  ``fn`` must be a pure
        function of its positional arguments (no captured backend values)."""
        raise NotImplementedError(f"backend {self.name!r} does not support automatic differentiation")

    def __repr__(self):
        return f"<ssapy.dynamics backend {self.name}>"


class NumpyBackend(Backend):
    name = "numpy"

    def __init__(self):
        for f in _UNARY:
            setattr(self, f, getattr(np, f))

    def stack(self, items):
        return np.array([np.asarray(i, dtype=float).reshape(()) for i in items], dtype=float)

    def concatenate(self, parts):
        return np.concatenate([np.atleast_1d(np.asarray(p, dtype=float)) for p in parts])

    def zeros(self, n):
        return np.zeros(n)

    def matrix(self, rows):
        return np.array(rows, dtype=float)

    def length(self, v):
        return np.shape(v)[0]

    def dot(self, a, b):
        return float(np.dot(a, b))

    def cross(self, a, b):
        return np.cross(a, b)

    def matmul(self, A, b):
        return np.asarray(A) @ np.asarray(b)

    def transpose(self, A):
        return np.transpose(A)

    def sum(self, v):
        return np.sum(v)

    def arctan2(self, y, x):
        return np.arctan2(y, x)

    def where(self, cond, a, b):
        return np.where(cond, a, b)

    def take(self, table, index):
        return np.asarray(table)[int(index)]


class JaxBackend(Backend):
    name = "jax"

    def __init__(self):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as exc:  # pragma: no cover - exercised without jax
            raise BackendUnavailableError(
                "The jax backend needs JAX, a dependency of SSAPy: pip install 'jax>=0.4.30'") from exc
        # Float64 is required (GPS seconds, metres at GEO).  The public entry
        # points (``get_backend("jax")``, ``jax_function``) enable it for the
        # process; SSAPy's propagation engine instead scopes it to its calls.
        self.jax, self.jnp = jax, jnp
        for f in _UNARY:
            setattr(self, f, getattr(jnp, f))

    def stack(self, items):
        jnp = self.jnp
        return jnp.stack([jnp.asarray(i, dtype=jnp.float64).reshape(()) for i in items])

    def concatenate(self, parts):
        jnp = self.jnp
        return jnp.concatenate([jnp.atleast_1d(jnp.asarray(p, dtype=jnp.float64)) for p in parts])

    def zeros(self, n):
        return self.jnp.zeros(n)

    def matrix(self, rows):
        jnp = self.jnp
        return jnp.stack([self.stack(r) for r in rows])

    def length(self, v):
        return v.shape[0]

    def matmul(self, A, b):
        return A @ b

    def transpose(self, A):
        return A.T

    def sum(self, v):
        return self.jnp.sum(v)

    def arctan2(self, y, x):
        return self.jnp.arctan2(y, x)

    def where(self, cond, a, b):
        return self.jnp.where(cond, a, b)

    def take(self, table, index):
        return self.jnp.asarray(table)[index.astype(int) if hasattr(index, "astype") else int(index)]

    def grad(self, fn, argnum=0):
        return self.jax.grad(fn, argnums=argnum)


class CasadiBackend(Backend):
    """CasADi backend.  ``sym="SX"`` (default) builds scalar expression graphs:
    fast, expandable and with cheap exact Hessians.  ``sym="MX"`` builds
    matrix graphs, needed for very large tables (gathers are one node)."""

    name = "casadi"
    symbolic = True

    def __init__(self, sym="SX"):
        try:
            import casadi as ca
        except ImportError as exc:  # pragma: no cover - exercised without casadi
            raise BackendUnavailableError(
                "The casadi backend needs CasADi: pip install 'llnl-ssapy[casadi]'") from exc
        if sym not in ("SX", "MX"):
            raise ValueError("sym must be 'SX' or 'MX'")
        self.ca, self.sym = ca, sym
        self.S = getattr(ca, sym)
        names = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "abs": "fabs"}
        for f in _UNARY:
            setattr(self, f, getattr(ca, names.get(f, f)))

    def stack(self, items):
        return self.ca.vertcat(*items)

    def concatenate(self, parts):
        return self.ca.vertcat(*parts)

    def zeros(self, n):
        return self.ca.DM.zeros(n, 1)

    def matrix(self, rows):
        ca = self.ca
        return ca.vertcat(*[ca.horzcat(*r) for r in rows])

    def length(self, v):
        return v.shape[0]

    def dot(self, a, b):
        return self.ca.dot(a, b)

    def cross(self, a, b):
        return self.ca.cross(a, b)

    def matmul(self, A, b):
        return self.ca.mtimes(A, b)

    def transpose(self, A):
        return A.T

    def sum(self, v):
        return self.ca.sum1(v)

    def arctan2(self, y, x):
        return self.ca.atan2(y, x)

    def where(self, cond, a, b):
        return self.ca.if_else(cond, a, b)

    def take(self, table, index):
        ca = self.ca
        table = np.asarray(table, dtype=float)
        n = table.shape[0]
        if n == 1:
            return ca.DM(table[0])
        if self.sym == "MX" and n > 16:
            T = ca.MX(ca.DM(table))
            return ca.vertcat(*[T[index, j] for j in range(table.shape[1])])
        out = ca.DM(table[n - 1])
        for i in range(n - 2, -1, -1):
            out = ca.if_else(index < i + 0.5, ca.DM(table[i]), out)
        return out

    def grad(self, fn, argnum=0):
        ca = self.ca

        def g(*args):
            syms, call = [], []
            for a in args:
                if isinstance(a, (int, float)) or (hasattr(a, "shape") and not hasattr(a, "is_symbolic")):
                    a = ca.DM(np.asarray(a, dtype=float))
                s = self.S.sym("a", a.shape[0], a.shape[1]) if hasattr(a, "shape") else self.S.sym("a")
                syms.append(s)
                call.append(a)
            val = fn(*syms)
            G = ca.Function("grad", syms, [ca.gradient(val, syms[argnum])])
            return G(*call)
        return g


_cache = {}


def get_backend(backend="numpy", enable_x64=True):
    """Return a backend instance from a name (``"numpy"``, ``"jax"``,
    ``"casadi"``, ``"casadi-mx"``) or pass a backend through unchanged.

    Orbital dynamics need float64, so ``"jax"`` sets
    ``jax_enable_x64`` for the process unless ``enable_x64=False`` (then
    work inside ``with jax.enable_x64(True):`` yourself)."""
    if isinstance(backend, Backend):
        return backend
    key = str(backend).lower()
    if key == "jax" and enable_x64:
        try:
            import jax
            jax.config.update("jax_enable_x64", True)
        except ImportError:
            pass    # JaxBackend() raises the informative error
    if key not in _cache:
        if key == "numpy":
            _cache[key] = NumpyBackend()
        elif key == "jax":
            _cache[key] = JaxBackend()
        elif key in ("casadi", "casadi-sx"):
            _cache[key] = CasadiBackend("SX")
        elif key == "casadi-mx":
            _cache[key] = CasadiBackend("MX")
        else:
            raise ValueError(f"unknown backend {backend!r}")
    return _cache[key]
