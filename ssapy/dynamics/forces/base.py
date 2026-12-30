"""Base class of perturbing forces and frame helpers."""

from ..core import Component, _Context

__all__ = ["Force", "ForceSum", "rtn_basis", "ntw_basis", "to_frame", "from_frame", "central_parameter"]


class Force(Component):
    """A perturbing acceleration in the inertial (GCRF) frame, m/s^2.

    Subclasses implement :meth:`accel`.  Forces that take control inputs list
    them in :attr:`controls` (tuple of :class:`~ssapy.dynamics.Variable`);
    the hosting formulation collects them, and ``ctx.u`` maps their names to
    backend scalars.  Runtime parameters are declared by
    :meth:`~ssapy.dynamics.Component.own_parameters` and read from ``ctx.p``.
    """

    controls = ()

    def accel(self, xp, t, r, v, ctx):
        """Acceleration at model time ``t`` (seconds since the span epoch),
        inertial position ``r`` [m] and velocity ``v`` [m/s]."""
        raise NotImplementedError


class ForceSum(Force):
    """Sum of forces: collects their controls (names must be unique) and
    parameters, and adds their accelerations.  Formulations hold their force
    lists in one of these."""

    component_attrs = ("forces",)

    def __init__(self, forces=()):
        forces = list(forces)
        for f in forces:
            if not isinstance(f, Force):
                raise TypeError(f"{f!r} is not a Force")
        self.forces = forces
        self.controls = tuple(c for f in forces for c in f.controls)
        names = [c.name for c in self.controls]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate control names {names}; give each controlled force distinct names")

    def context(self, p, u):
        """Evaluation context: parameter dict and this sum's named controls
        taken from the control vector ``u`` (in :attr:`controls` order)."""
        return _Context(p=p, u={c.name: u[i] for i, c in enumerate(self.controls)})

    def accel(self, xp, t, r, v, ctx):
        a = None
        for f in self.forces:
            ai = f.accel(xp, t, r, v, ctx)
            a = ai if a is None else a + ai
        return xp.zeros(3) if a is None else a

    def __repr__(self):
        return f"ForceSum({self.forces!r})"


def central_parameter(central, mu):
    """``(name, default)`` of a central body's GM parameter: ``mu_<central>``
    with SSAPy's constant as default unless ``mu`` is given."""
    from ... import constants
    central = str(central).lower()
    if mu is None:
        mu = getattr(constants, f"{central.upper()}_MU", None)
        if mu is None:
            raise ValueError(f"no default GM for central body {central!r}; pass mu=")
    return f"mu_{central}", float(mu)


def rtn_basis(xp, r, v):
    """Radial, transverse (along-track in the orbit plane), normal unit vectors."""
    rhat = r / xp.norm(r)
    h = xp.cross(r, v)
    nhat = h / xp.norm(h)
    that = xp.cross(nhat, rhat)
    return rhat, that, nhat


def ntw_basis(xp, r, v):
    """SSAPy's NTW basis (:func:`ssapy.utils.ntw_to_r`): T along velocity,
    W along r x v, N = T x W."""
    that = v / xp.norm(v)
    w = xp.cross(r, v)
    what = w / xp.norm(w)
    n = xp.cross(that, what)
    nhat = n / xp.norm(n)
    return nhat, that, what


def from_frame(xp, basis, comps):
    """Inertial vector from components along a basis."""
    a, b, c = basis
    return comps[0] * a + comps[1] * b + comps[2] * c


def to_frame(xp, basis, vec):
    """Components of an inertial vector along a basis."""
    return xp.stack([xp.dot(e, vec) for e in basis])
