# v0.7.0 (2023-10-20)
# v1.1.0 (2025-7-10)
# v1.1.1 (2025-8-8)
# v1.1.2 (2025-9-9)
# v1.1.3 (2025-10-23)
# Unreleased
- JAX (`jax>=0.4.30`) is now a core dependency; CasADi remains optional (`llnl-ssapy[casadi]`).
- New `ssapy.dynamics` package: differentiable equations of motion written once and evaluated with NumPy, JAX or CasADi (optional, `llnl-ssapy[casadi]`), as plain functions for SciPy, diffrax or CasADi optimisers (no integrators are imposed).
  - Force models reproducing every legacy `Accel` (harmonics, third bodies, SRP, Earth radiation, drag, scheduled burns), with smooth variants for optimisation; gravitational parameters are runtime parameters.
  - Time-dependent data bound to a `TimeSpan` and represented as exact kernel segments or smooth Chebyshev refits.
  - Formulation families: perturbed orbit (Cartesian, modified equinoctial), CR3BP / CR3BP Hamiltonian / BCR4BP, relative motion (CW, two-body LVLH, perturbed), `HamiltonianSystem` (EOM by AD), wrappers (`Scaled`, `FixedParameters`, `WithMass`).
  - `ForceAccel` runs the new forces inside the existing propagators.
- Numerical propagators (`RK4Propagator`, `RK8Propagator`, `RK78Propagator`, `SciPyPropagator`) take `backend="auto" | "jax" | "legacy"`. The default `"auto"` runs large jobs on the new compiled JAX engine (`ssapy.fast_propagation`) when the force model converts. It steps exactly onto output times and maneuver breakpoints, keeps the legacy burn-up/Moon-impact termination, takes per-orbit `propkw` parameters, and threads batches; 100 orbits over 3 days run 30-100x faster. `backend="legacy"` restores the previous code paths. Small jobs, custom `Accel`s and unsupported SciPy options stay on the legacy code automatically.
- New `stm(orbit, times)`, `sensitivities(orbit, times, wrt=(...))`, `parameter_names()` and `linearize(...)` on those propagators: state transition matrices and force-parameter sensitivities (`area`, `CR`, `mu_earth`, ...) by automatic differentiation.
- `LeastSquaresOptimizer` uses exact propagation derivatives (including fitted `propkw` parameters) for its Jacobian and covariance when the propagator runs on the JAX engine; only the observation model is finite-differenced.
- The propagation engine scopes `jax_enable_x64` to its own calls; `ssapy.dynamics.get_backend("jax")` and `dyn.jax()` still enable it for the process (opt out with `enable_x64=False`).
- `SciPyPropagator` on the engine tightens `rtol`/`atol` by 30x so results are at least as accurate as SciPy at the same nominal settings.
- `MoonPosition`, `SunPosition`, `PlanetPosition` and `MoonOrientation` evaluate the JPL Chebyshev records directly with vectorised NumPy by default (~9x faster per call, sub-millimetre agreement). Use `method="jplephem"` or `SSAPY_EPHEMERIS_METHOD=jplephem` for the previous path.
- `RVProbability.lnprob_many` / `chi_many` / `resid_many`, and `EmceeSampler(vectorize=None)`, evaluate all walkers in one batched propagation (bitwise identical, ~15x faster emcee fits); the LM optimisers batch their finite-difference Jacobians.
