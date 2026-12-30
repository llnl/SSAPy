"""Control and scheduled accelerations."""

import numpy as np

from ..core import Dim, Variable
from .base import Force, from_frame, ntw_basis, rtn_basis

__all__ = ["ControlAcceleration", "ScheduledAcceleration"]

_FRAMES = ("inertial", "rtn", "ntw")


def _basis(xp, frame, r, v):
    if frame == "rtn":
        return rtn_basis(xp, r, v)
    if frame == "ntw":
        return ntw_basis(xp, r, v)
    return None


class ControlAcceleration(Force):
    """Acceleration given by three control inputs, in the inertial, RTN or
    NTW frame.  This is how optimisers steer.

    Parameters
    ----------
    frame : {"inertial", "rtn", "ntw"}
    names : tuple of 3 str
        Control names, default ``("ux", "uy", "uz")``.
    """

    def __init__(self, frame="inertial", names=("ux", "uy", "uz")):
        if frame not in _FRAMES:
            raise ValueError(f"frame must be one of {_FRAMES}")
        if len(names) != 3:
            raise ValueError("need three control names")
        self.frame = frame
        self.controls = tuple(Variable(n, Dim.ACCELERATION, f"{frame} control acceleration") for n in names)

    def accel(self, xp, t, r, v, ctx):
        u = [ctx.u[c.name] for c in self.controls]
        if self.frame == "inertial":
            return xp.stack(u)
        return from_frame(xp, _basis(xp, self.frame, r, v), u)

    def __repr__(self):
        return f"ControlAcceleration({self.frame!r})"


class ScheduledAcceleration(Force):
    """Constant acceleration switched on and off at given times, as
    :class:`ssapy.accel.AccelConstNTW`.

    Parameters
    ----------
    accel : array_like (3,)
        Acceleration [m/s^2] in ``frame``.
    times : array_like
        Model times (seconds since the span epoch) alternating on, off, on...
        Use :meth:`from_gps` for absolute GPS times.
    frame : {"ntw", "rtn", "inertial"}
    ramp : float or None
        ``None`` switches instantly, exactly as SSAPy (``smooth = False``).
        A positive value switches with ``tanh`` ramps of that many seconds
        (smooth).  For optimisation prefer phase boundaries in the OCP.
    """

    def __init__(self, accel, times, frame="ntw", ramp=None):
        times = np.asarray(times, dtype=float)
        if np.any(np.diff(times) < 0):
            raise ValueError("times must be sorted")
        if frame not in _FRAMES:
            raise ValueError(f"frame must be one of {_FRAMES}")
        self.a = np.asarray(accel, dtype=float)
        self.times, self.frame = times, frame
        self.ramp = None if ramp is None else float(ramp)
        self.smooth = self.ramp is not None

    @classmethod
    def from_gps(cls, accel, gps_times, epoch, **kw):
        return cls(accel, np.asarray(gps_times, dtype=float) - float(epoch), **kw)

    def _switch(self, xp, t):
        on = 0.0
        for i, tb in enumerate(self.times):
            if not np.isfinite(tb):
                step = 1.0 if tb < 0 else 0.0
            elif self.ramp is None:
                step = xp.where(t > tb, 1.0, 0.0)
            else:
                step = 0.5 * (1 + xp.tanh((t - tb) / self.ramp))
            on = on + (step if i % 2 == 0 else -step)
        return on

    def accel(self, xp, t, r, v, ctx):
        comps = [float(c) for c in self.a]
        vec = xp.stack(comps) if self.frame == "inertial" else from_frame(xp, _basis(xp, self.frame, r, v), comps)
        on = self._switch(xp, t)
        if not np.any(np.isfinite(self.times)):    # no finite switch times: constant
            return on * vec
        # Exactly zero while off, even where the NTW/RTN basis is undefined (v = 0).
        return xp.where(on != 0, on * vec, xp.zeros(3))

    def __repr__(self):
        return f"ScheduledAcceleration({self.frame!r}, {len(self.times)} times, ramp={self.ramp})"
