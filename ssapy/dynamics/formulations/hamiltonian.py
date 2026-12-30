"""Hamiltonian formulations: the equations of motion are *derived* from a
Hamiltonian by automatic differentiation.

A subclass only writes ``H(t, q, p)``; :class:`HamiltonianSystem` supplies
``qdot = dH/dp`` and ``pdot = -dH/dq + Q(u)``.  With JAX or CasADi the
gradients come from AD, so new canonical formulations (different
coordinates, regularisations, averaged Hamiltonians) cost one function.  For
the NumPy backend a subclass may provide :meth:`hamiltonian_gradient`;
otherwise NumPy evaluation is unsupported.  Because the Hamiltonian is a
first-class object, reachability and conservation analyses can evaluate it
and its derivatives directly.
"""

from ..core import Dynamics

__all__ = ["HamiltonianSystem"]


class HamiltonianSystem(Dynamics):
    """Base class: canonical coordinates ``q``, momenta ``p``.

    Subclasses set :attr:`coordinates` and :attr:`momenta` (tuples of
    :class:`~ssapy.dynamics.Variable`, equal length) and implement
    :meth:`hamiltonian`.  Controls enter as generalized forces through
    :meth:`generalized_force` (default: none).
    """

    coordinates = ()
    momenta = ()

    @property
    def states(self):
        return tuple(self.coordinates) + tuple(self.momenta)

    @property
    def ndof(self):
        return len(self.coordinates)

    def hamiltonian(self, xp, t, q, p, params):
        raise NotImplementedError

    def hamiltonian_gradient(self, xp, t, q, p, params):
        """Optional analytic ``(dH/dq, dH/dp)``; used by the NumPy backend."""
        return None

    def generalized_force(self, xp, t, q, p, u, params):
        return None

    def energy(self, xp, t, x, params=None):
        """Value of the Hamiltonian; ``params`` default to parameter defaults."""
        n = self.ndof
        p = {q.name: q.default for q in self.parameters()}
        p.update(params or {})
        return self.hamiltonian(xp, t, x[:n], x[n:], p)

    def rhs(self, xp, t, x, u, p):
        n = self.ndof
        q, mom = x[:n], x[n:]
        grads = self.hamiltonian_gradient(xp, t, q, mom, p)
        if grads is None:
            names = sorted(p)

            def H(z, tt, *vals):
                return self.hamiltonian(xp, tt, z[:n], z[n:], dict(zip(names, vals)))

            dz = xp.grad(H, 0)(x, t, *[p[k] for k in names])
            dHdq, dHdp = dz[:n], dz[n:]
        else:
            dHdq, dHdp = grads
        Q = self.generalized_force(xp, t, q, mom, u, p)
        pdot = -dHdq if Q is None else -dHdq + Q
        return xp.concatenate([dHdp, pdot])
