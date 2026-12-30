API Reference Guide
*******************
SSAPy: Space Situational Awareness for Python

When executing

    >>> import ssapy

a subset of the full SSAPy package is imported into the python environment.
Some packages must be imported explicitly, so as to avoid importing unnecessary
and/or heavy dependencies.  Below lists the packages available in the ``ssapy`` namespace.

   .. autosummary::
      :toctree: modules
      :template: automodapi_templ.rst

      ssapy.accel
      ssapy.body
      ssapy.compute
      ssapy.constants
      ssapy.correlate_tracks
      ssapy.dynamics
      ssapy.dynamics.data
      ssapy.dynamics.forces
      ssapy.dynamics.formulations
      ssapy.ellipsoid
      ssapy.ephemeris
      ssapy.fast_propagation
      ssapy.gravity
      ssapy.io
      ssapy.linker
      ssapy.orbit_solver
      ssapy.orbit
      ssapy.particles
      ssapy.propagator
      ssapy.rvsampler
      ssapy.utils
