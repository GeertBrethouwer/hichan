# HiCHAN — high-order DNS of channel flow with passive scalars (CPU and Grace Hopper GPUs)

HiCHAN solves the incompressible Navier–Stokes equations in a plane channel, together with any number
(up to 16) of passive scalars, with the method of

> P. Lenaers, P. Schlatter, G. Brethouwer, A. V. Johansson, *A new high-order method for the simulation of
> incompressible wall-bounded turbulent flows*, J. Comput. Phys. 272 (2014) 108–126.

* **x, z (streamwise, spanwise):** Fourier series, pseudo-spectral nonlinear terms, 3/2-rule dealiasing.
* **y (wall-normal):** collocated compact finite differences on an arbitrary (e.g. tanh-stretched) grid, with
  the (3-4-3) fourth-order or (3-5-6-5-3) sixth-order schemes of the paper, or (`fd_order = 8`) an eighth-order
  scheme: tridiagonal with a 7-point right-hand side, explicit one-sided wall rows (5 points for D1, 6 for D2) and
  tridiagonal rows 2–3 with 4-point right-hand sides (the scheme of FDCHAN). Coefficients are computed directly
  on the non-uniform grid. First and second derivatives are both compact (`A1 f' = B1 f`, `A2 f'' = B2 f`).
* **Pressure:** influence-matrix method. Continuity is satisfied exactly at **every** grid point, including the
  walls, so the discrete divergence is at round-off level (1e-15 to 1e-10, depending on grid and resolution).
* **Alternative formulation (`ns_method = 'vv'`):** the velocity–vorticity method of Lluesma-Rodríguez,
  Álcantara-Ávila, Pérez-Quiles and Hoyas, *A code for simulating heat transfer in turbulent channel flow*,
  Mathematics 9 (2021) 756 (Kim–Moin–Moser formulation for φ = ∇²v and ω_y; SMR RK3 with implicit viscous
  terms, Eqs. 30–32), on the same compact finite differences, FFTs, decomposition, scalars and buoyancy. See
  *Velocity–vorticity option* below.
* **Time:** low-storage 3-stage RK3 (Table 1 of the paper), or with `rk_stages = 4` the 4-stage third-order
  scheme of the SIMSON user guide (Chevalier et al. 2007, Table 5.1; see PERF.md). The viscous terms are either explicit (Appendix B.1,
  `visc_theta = 0`, the default and the variant the paper recommends for channel flow, Sec. 6) or implicit with
  the θ-method (Appendix B.2, `visc_theta > 0`, e.g. 0.5 = Crank–Nicolson). Scalar diffusion uses the same
  θ-method (`scal_theta`, default 0.5), or explicit RK3 when θ = 0.
* **Scalars:** up to 16 passive or active scalars. Active scalars act on the flow through a Boussinesq
  buoyancy term, with gravity in an arbitrary direction.
* **Parallelisation:** 2D pencil decomposition with MPI. On GPUs it uses OpenACC, cuFFT and NVIDIA **cuDecomp**
  (autotuned process grid and NCCL/NVSHMEM/MPI transposes). That design is taken from
  [CaNS](https://github.com/CaNS-World/CaNS) v4.2.0 (see *What was taken from CaNS* below).

## Contents

```
src/types.f90      kinds
src/param.f90      input (namelists in input.nml)
src/compact.f90    grid, compact-scheme coefficients on non-uniform grids, quadrature
src/decomp.f90     pencil decomposition and transposes (cuDecomp or MPI_Alltoallv)
src/fft.f90        physical x-pencil <-> spectral z-pencil transforms (cuFFT / FFTW), dealiasing
src/ysolve.f90     wall-normal column solvers: derivatives, influence-matrix pressure step, scalar Helmholtz,
                   velocity-vorticity (phi, omega_y) solver
src/rk.f90         nonlinear terms (advective or rotational form), RK3 step, CFL
src/fields.f90     field storage
src/timer.f90      optional timers: report per code part, time per step
src/stats.f90      statistics (Parseval, spectral space), log
src/io.f90         restart files (MPI-IO), 3D fields (MPI-IO + XDMF)
src/initflow.f90   initial conditions
src/main.f90       main program
configs/           machine settings (arrhenius.mk, generic_gpu.mk)
examples/          input_reference.nml (every input item, commented), ts_wave (paper Sec. 5.1, check.py),
                   scalar_check (exact laminar scalar solutions), rayleigh_benard and vertical_channel
                   (active scalars, check.py), retau180, retau395 (paper Sec. 5.3), arrhenius_job.sh
tools/             build_cudecomp.sh, get_diezdecomp.sh, os_mode.py (Orr–Sommerfeld modes), plot_stats.py (wall units),
                   restart_slices.py (2D slices from a restart file -> .mat), plot_slices.m (MATLAB/Octave),
                   mean_tauw.m (time-averaged tau_w, u_tau, Re_tau and wall scalar gradients from
                   log.dat, written to utau.dat; MATLAB/Octave),
                   plot_timing.m (time per step and its parts, spikes; with timing = .true.),
                   ygrid.f90 (y and dy, optionally y+ and dy+, for given ny/grid type/alpha: make ygrid;
                   build/ygrid 193 tanh 4.0 395)
```

## The numerical method in brief

All wall-normal work is done in spectral space on z-pencils `f(kx, kz, y)`. One GPU thread handles one
wavenumber pair and marches sequentially in `y`. Consecutive threads access consecutive `kx`, so memory access
is coalesced. Only *banded* matrices are factorised (LU without pivoting, on the fly). The dense operators
`D1 = A1⁻¹B1` and `D2 = A2⁻¹B2` are never formed, which keeps the cost at O(Ny) per wavenumber pair (Sec. 4).

**Pressure step** (explicit viscous terms, Appendix B.1). With `φ = β_q Δt p` and the RK right-hand side `r`:

```
u = r_x − i kx φ,   w = r_z − i kz φ,   v = r_y − D1 φ        (interior points)
u = v = w = 0 at the walls,     i kx u + i kz w + D1 v = 0     at all points
```

The Poisson operator is factorised as `D1² − k² = (D1 + k)(D1 − k)` (Sec. 4.1, Appendix A). With `ψ = (D1 − k)φ`,
the problem becomes two first-order banded problems:

```
(B1 + k A1) ψ = A1 g      (first row replaced by ψ(−1) = μ)
(B1 − k A1) φ = A1 ψ      (last row replaced by φ(+1) = b)
```

Here `g` is the Poisson right-hand side, including the boundary-error terms σ (Eqs. 21, B.2). Six quantities
cannot be imposed by the banded solves:

* μ and b,
* the two wall values of `g`,
* the two wall corrections σ_b, σ_t of `v` (Eqs. 27–30).

They are found by superposition with six homogeneous solutions. Their 6×6 influence matrix depends only on
`k = |(kx, kz)|`, not on Δt, so it is computed and inverted **once** at start-up (Eqs. 23–25 and B.9–B.22,
merged into a single superposition). Each RK substep then costs two pairs of banded solves per wavenumber pair.
The result solves the discrete system of the paper exactly (up to round-off): `u, w` from the momentum
equations, and continuity at every point.

**Implicit viscous terms** (`visc_theta > 0`, Appendix B.2). With `c = θ β_q Δt/Re` and
`L = (1 + c k²) I − c D2`, the discrete problem is

```
L u + i kx φ = r_x,   L v + D1 φ = r_y,   L w + i kz φ = r_z      (interior points)
u = v = w = 0 at the walls,     i kx u + i kz w + D1 v = 0          at all points
```

Taking the divergence gives the pressure equation (cf. Eq. B.32):

```
(D1² − k²) φ = R + C v + δ_b d1(:,1) + δ_t d1(:,N),     C = c (D1 D2 − D2 D1)
```

Because `D1` and `D2` do not commute, `v` appears on the right-hand side. As in Appendix B.2 this term is
**lagged and iterated** (initial guess `v^q`). Everything else in each iteration is solved exactly by
superposition:

* the factorised Poisson solve (as in the explicit case),
* the A2-premultiplied Helmholtz solves `[(1+ck²)A2 − cB2] v = A2 g` (Eqs. B.29–B.31), with their boundary
  errors,
* the wall corrections δ_b, δ_t (the σ of the paper),
* continuity at the walls.

The 6×6 influence matrix (Eq. B.41) and the 2×2 Helmholtz wall corrections depend only on `k` and `c`. They are
cached for each of the three RK substeps and recomputed only when Δt changes; with adaptive Δt the step is kept
piecewise constant. The iteration stops when `max|v^{m+1} − v^m| < impl_tol·max|v|` or after `impl_maxit`
iterations. Each iteration reduces the error by 1–3 orders of magnitude (cf. Fig. 9 of the paper), and 5–10
iterations reach round-off. At convergence the result is the exact discrete θ-method solution, with the
divergence at round-off. Differences from B.2:

* the Poisson operator is factorised exactly as `(D1+k)(D1−k)`, so the term `k(D1A2 − A2D1)p` of Eq. (B.46)
  does not have to be lagged;
* only `C v` is iterated.

The constant-flow-rate correction uses the implicit response `L⁻¹·1` of the mean flow, so it stays exact.

**Scalars** (θ-method, the same formulation as B.2). HiCHAN solves `[(1 + c k²) A2 − c B2] s = A2 r` with
Dirichlet (`s = g`) or Neumann (`D1 s = g`) walls, where `c = θ β_q Δt/(Re Pr)`. Premultiplying by `A2` couples
the unknown wall values of the operator into the first interior rows. This is the boundary error that the paper
corrects with σ, and it is corrected here by superposition in the same way. No iteration is needed, because there
is no pressure coupling. The banded matrix and the right-hand sides of the homogeneous problems are real, so one
complex banded solve gives two homogeneous solutions: a scalar costs two banded solves per wavenumber pair and
substep with Dirichlet walls, three with a Neumann wall. With explicit diffusion (θ = 0) only the wall values
are set. The explicit part `(1−θ)` and the right-hand side follow Eq. (13).

**Nonlinear terms.** Two forms are available:

* `nl_form = 'rotational'` (default): `u × ω`, with the pressure becoming the total pressure. It needs 9 FFTs per
  RK stage for the velocity. Because `u·(u×ω) = 0` holds exactly at every collocation point, the nonlinear term
  cannot create kinetic energy, so this form is robust.
* `'advective'`: the form used in the paper, 15 FFTs per stage. It is equally accurate on a resolved grid: one
  test showed a truncation-size difference to the rotational form of 3e-5 → 7e-6 for ny = 33 → 129. But with
  collocated compact differences on a stretched grid it is not discretely energy conserving. In a deliberately
  under-resolved test (32×65×32 at Re_τ ≈ 180), it blew up during the transition from strong random noise, while
  the rotational form stayed stable. Restarted from the developed turbulent field, it ran stably. Use it at DNS
  resolution, or start transition with the rotational form.

**Scalar advection** (`scal_form` in `&scalars`):

* `'advective'` (default): `u·∇s`, 4 FFTs per scalar and RK stage.
* `'divergence'`: `∇·(u s)`. Also 4 FFTs. It conserves the mean scalar exactly, but not the variance.
* `'skew'`: `½[u·∇s + ∇·(u s)]`, 8 FFTs. It **conserves the scalar variance ∫s² discretely, except for
  a truncation error of the wall rows in y**, so grid-scale
  scalar fluctuations cannot grow through advection. This is the robust choice for under-resolved scalars:
  high Péclet number at the grid scale, Pr > 1, or active scalars, where scalar noise feeds back into the
  flow.
  * In x and z the dealiased Fourier products give exact conservation.
  * In y, conservation requires a first derivative that is skew-adjoint with respect to a positive quadrature.
    The compact D1 built directly on a stretched grid is far from that: for tanh, α_s = 3, its interior
    non-skewness is O(0.4), and even the skew-symmetric form then lets the variance grow. The skew form
    therefore uses `D1m = (dy/dξ)⁻¹ D_ξ`, the same compact scheme applied on the uniform computational grid
    ξ and mapped to y. Its interior is skew-adjoint to 1e-7 in the weights `(dy/dξ)Δξ`.
  * D1m converges at the same rate as D1, but on strongly stretched grids its error constant is larger
    (2–30× for α_s = 2–3). The momentum equations always use the compact D1.

With the default form each scalar adds 4 FFTs. The time step comes from the RK3 stability limits: CFL
`cfl` (< √3) and explicit diffusion `cfl_visc` (< 2.51). The spectral radius of `D2` is computed numerically on
the actual grid.

**Active scalars (Boussinesq).** Each scalar can act on the flow through the buoyancy term

```
du/dt + ... = ... - sum_n ri(n) * s_n * e_g ,       e_g = gravity/|gravity|
```

`gravity` is the direction in which gravity acts and may point in any direction: (0,−1,0) for a horizontal
channel, (−1,0,0) for a vertical channel with upward flow, or oblique. `ri(n) = g β ΔT_ref h/U_ref²` is the
Richardson number of scalar n; it is positive for a scalar that makes the fluid lighter, such as temperature, and
negative for one that makes it heavier, such as salinity. `ri(n) = 0` keeps the scalar passive. Between the walls
(gap 2h, scalar difference Δs), the Rayleigh number is `Ra = 8 ri Δs re² pr`.

The term is linear in the scalars, so it is added exactly in spectral space, explicitly with the RK3 weights and
using the scalar at the current stage. Its mean part is taken up by the hydrostatic pressure (wall-normal
component) or drives the mean flow (streamwise and spanwise components; the CFR correction acts on the
streamwise part). The time step also respects the internal-gravity-wave limit `Δt ≤ cfl/N`, with
`N² = |ri| max|dS/dy|` from the mean stratification.

**Forcing.** Constant flow rate (`cfr`, exact correction of the mean flow, which is valid for explicit viscous
terms) or constant pressure gradient (`cpg`).

### Velocity–vorticity option (`ns_method = 'vv'`)

This option follows Lluesma-Rodríguez et al., Mathematics 9 (2021) 756. The pressure is eliminated.
For each wavenumber pair with k² = kx² + kz² > 0, the code evolves

```
∂φ/∂t  = h_v + (1/Re) ∇²φ,     ∇²v = φ,           h_v = −k² N_y − D1(i kx N_x + i kz N_z)
∂ω/∂t  = h_g + (1/Re) ∇²ω,                        h_g = i kz N_x − i kx N_z
v = 0 and dv/dy = 0 at the walls;  ω = 0 at the walls
u = (i kx D1 v − i kz ω)/k²,    w = (i kz D1 v + i kx ω)/k²
```

Here `N` is the nonlinear term plus buoyancy, in the same rotational or advective form as `'im'`. The mean flow
(k = 0) obeys the 1D diffusion equations for U(y) and W(y), with the CFR or CPG forcing and the mean
buoyancy force.

* **Time integration:** the three-substep RK3 of Spalart, Moser & Rogers (1991), as in the paper (Eqs. 30–32).
  The nonlinear terms use the RK3 weights γ, ζ. The viscous terms are implicit with α = (29/96, −3/40, 1/6) and
  β = (37/160, 5/24, 1/6). Each substep needs one Helmholtz problem for ω, one for φ, and one Poisson problem
  for v.
* **Spatial discretisation:** every y-operator is the A2-premultiplied compact operator,
  `[(1+ck²)A2 − cB2] f = A2 r`. The two Dirichlet conditions are applied with the same τ (wall-row) correction
  as the scalars. The four conditions on v are applied by superposition with two homogeneous solutions
  (φ = 1 at one wall): v = 0 by the Poisson problem, and dv/dy = 0 by a cached 2×2 influence matrix per
  wavenumber and RK substep. Everything is banded, O(Ny) per wavenumber, one GPU thread per (kx, kz), without
  iterations. This is cheaper than the implicit B.2 option of `'im'`.
* **Continuity** holds exactly (to round-off) at all interior points, because u and w are built from v with
  the same compact D1. The wall condition dv/dy = 0 uses the derivative chosen by `vv_neumann`:
  * `'explicit'` (default): 6-point one-sided derivative at the wall (5th order). This is markedly more
    accurate than the compact closure (table below). The compact D1 of v at the wall row is then not exactly
    zero but of truncation size, so `div_max` in `log.dat` reports this wall-row value (≈1e-9 for a resolved
    linear mode; up to 1e-2 in strongly under-resolved transition). u = w = 0 at the walls exactly.
  * `'compact'`: the boundary row of the compact D1. The divergence is then at round-off at every point,
    including the walls, but with the legacy wall closure it is less accurate. The initial velocity is first
    corrected (a cubic in y, proportional to its wall mismatch) so that it satisfies this row.
  * **Start-up with `'explicit'`:** the initial field satisfies the compact row, not the explicit one. With the
    legacy closure the jump in the first step leaves a first-order error in time, 1.5e-7 at Δt = 0.025 in the
    manufactured solution with Ny = 33, against a spatial error of 6e-5. Correcting the initial field as for `'compact'`
    restores 3rd order, but makes the total error 3–6× larger, so it is not done. With `y_closure = 'full_order'` both
    choices are 3rd order.
* **Restrictions and differences from `'im'`:**
  * The viscous terms are always implicit, so `visc_theta`, `impl_maxit` and `impl_tol` are ignored.
  * The time step obeys only the advective (and gravity-wave) limit, kept piecewise constant as in the
    implicit `'im'` option.
  * The pressure is not computed. `log.dat` still gives −dp/dx, τ_w and Re_τ.
  * Scalars are unchanged: θ-method, `scal_theta`, the same boundary conditions and sources.
  * Restart files hold u, v, w and the scalars, so a run can be restarted with either method; φ and ω are
    rebuilt from the velocity.

### Full-order wall closure (`y_closure = 'full_order'`)

The legacy wall rows of D1 and D2 are 3rd order (4th/5th with `fd_order = 8`) and limit the velocity to 4th order. This
option (in `&grid`; the default is `'legacy'`) replaces the rows without a centred compact stencil, 1, 2 or 3 per
wall for order 4, 6 or 8, by explicit rows on p+1 (D1) and p+2 (D2) points. The compact interior is unchanged, and the
influence-matrix and velocity–vorticity solvers use the same operators.

TS wave, Re = 5000, α = 1.12 (`examples/ts_wave`), 6th order, error of the decay rate at Ny = 65 / 129 with θ = 0.5,
Δt = 0.005:

| | `'legacy'` | `'full_order'` |
|---|---|---|
| `'im'` | 1.1e-7 / 2.1e-8 | 6.1e-7 / 9.6e-9 |
| `'vv'`, `vv_neumann = 'explicit'` | 6.4e-6 / 4.6e-7 | 5.5e-7 / 1.1e-8 |
| `'vv'`, `vv_neumann = 'compact'` | 4.2e-5 / 4.6e-6 | 1.7e-6 / 2.7e-8 |

The growth rate of one mode can profit from cancelling errors (`'im'`, Ny = 65); the error of the whole eigenfunction
of a growing wave (Re = 10⁴, α = 1, Ny = 65, `'im'`) falls from 2.8e-3 to 1.3e-4 (6th order) and from 4.0e-3 to 4.4e-5
(8th order). The manufactured solution (tests/README_MMS.md) gains a factor 300 at Ny = 33. There `vv_neumann = 'compact'`
is the better choice with this closure, clearly so for 8th order: the 6-point wall derivative of `'explicit'` is only 5th order.

* **Cost** (32 × 65 × 32, one scalar, one CPU core): 20–45 % more time per step. The half-bandwidths of B1/B2 grow from
  2/3 to 6/7 (6th order) and from 4/5 to 8/9 (8th order), which also costs memory (work array and stored pressure LU).
* **Time step:** the explicit viscous limit uses a bound of the norm of D2 (its eigenvalues can be complex), 1.6× (6th)
  and 3.4× (8th order) the legacy value at Ny = 65, and `cfl_visc` is capped at 1.5. This matters only where the
  viscous limit sets Δt.
* A coarse turbulent minimal channel (Re_b = 2800, 16×65×16, α_s = 3) runs stably to t = 40 with 6th and 8th order,
  Re_τ within 2 % of the legacy closure. Not yet run on a GPU.

### Differences from the paper (all deliberate)

* The paper's nested superposition (B.9 and Eq. 23) is merged into one 6×6 influence matrix per wavenumber.
  The banded solves (Sec. 4.1, App. A) are used unchanged. The discrete solution is the same.
* In the explicit scheme the viscous term is advanced with the RK3 weights `γ_q, ζ_q` (3rd order), not with
  `β_q` alone (Eq. B.1). With `β_q` alone the composition of the three sub-steps is only first-order accurate for
  the viscous term.
* The pressure of the last substep belongs to the time t − Δt/6, not to the time t of the velocity (3 and 4 stages).
  Compared at t it is only first-order accurate; the velocity is not affected.
* With explicit viscous terms, the time step obeys both RK3 limits (`cfl`, `cfl_visc`). With θ ≥ 1/2 (velocity
  or scalars) the diffusive limit is dropped; for 0 < θ < 1/2 it is applied with the effective diffusivity
  (1−2θ)ν.

## Validation (run on CPU in this repository; see `examples/`)

| test | result |
|---|---|
| Laminar Poiseuille, CFR | `dp/dx = 3/Re` exactly, divergence ~1e-15 |
| Decomposition independence | the same results on 1, 2, 3 and 4 ranks with process grids 1×1, 2×1, 1×2, 2×2, 3×1, 1×4 (identical to the printed 7 digits; the divergence differs at the 1e-16 level) |
| TS wave, Re = 5000, α = 1.12 (Sec. 5.1), grid α_s = 4 | the decay rate matches the eigenvalue of the semi-discrete system to 7e-10 (relative 3e-7). Against the Orr–Sommerfeld value (c_i = −2.4847e-3, as in the paper), the error at Ny = 65 is 2.6e-5 (4th order) and 3e-7 (6th order) |
| Scalars, steady laminar solutions | source with Dirichlet walls, Neumann/Dirichlet, Neumann/Neumann, θ = 0 and θ = 0.5/1: errors < 2e-8 (the output precision); wall fluxes exact |
| Constant pressure gradient | laminar U = Re dpdx (1−y²)/2 is kept exactly (Re_τ = 180, U_b = 60) |
| Turbulent channel, Re_b = 2800, 32×65×32 (very coarse), rotational form, 2 scalars | transition from noise, then sustained turbulence for t > 140 h/U_b. Short average (11 h/U_b): Re_τ = 181, centreline U⁺ = 18.2, u_rms⁺ peak 2.4, −uv⁺ peak 0.76. The divergence stays ~1e-14 throughout. This is only a stability check, not a converged DNS |
| Implicit viscous terms (B.2): TS wave, θ = 0.5, Δt = 0.002 | decay rate agrees with the semi-discrete eigenvalue to 6.6e-10, divergence 1e-20, 5 iterations to 2e-15 |
| Implicit, Δt = 0.02 and 0.05 (explicit viscous limit ≈ 0.006) | stable. Error 2.1e-8 → 1.4e-7 for θ = 0.5 (2nd order); 6.4e-5 → 1.7e-4 for θ = 1 (1st order); 8–13 iterations to 1e-13 |
| Implicit, laminar CFR / 1–4 ranks / OpenACC build | −dp/dx = 3/Re exactly; results independent of the decomposition; OpenACC host-fallback build identical |
| Implicit, turbulent channel (restart from the coarse Re_τ = 180 field) | stable, 6 iterations per substep, divergence ~5e-14. On this coarse CPU case an implicit step costs ≈ 1.6× an explicit one; there Δt is set by the advective CFL, so implicit pays off only when the viscous limit binds (fine near-wall spacing, low Re, low Pr) |
| Buoyancy, natural convection in a vertical channel (`examples/vertical_channel`) | gravity along −x, −z and oblique (−0.6, 0, −0.8): steady profile u = ri·re·(y³−y)/6 (projected on gravity) reproduced to 1.6e-6 (the residual start-up transient), v = 0 exactly |
| Buoyancy, onset of Rayleigh–Bénard convection (`examples/rayleigh_benard`) | growth rate changes sign at **Ra_c = 1707.78** (linear theory 1707.76), at k d = 3.117 |
| Buoyancy, 3D with oblique gravity, two active scalars | same results on 1, 3 and 4 ranks and with the OpenACC build |
| `'vv'`, laminar CFR | −dp/dx = 3/Re exactly |
| `'vv'`, TS wave, Re = 5000, α = 1.12, error of the decay rate vs. Orr–Sommerfeld | `vv_neumann = 'explicit'`: 6th order 6.4e-6 (Ny = 65), 4.6e-7 (Ny = 129); 4th order 3.9e-10 / 1.7e-8 (partly cancelling errors). `'compact'`: 4.2e-5 / 4.6e-6 (6th order), 4.3e-5 / 5.2e-6 (4th order), divergence 1e-20 at all points. (`'im'`: 1.1e-7 / 2.1e-8) |
| `'vv'`, Rayleigh–Bénard onset | Ra_c = 1707.80 (linear theory 1707.76) |
| `'vv'`, vertical channel natural convection | steady profile to 1.6e-6, v = 0 exactly |
| `'vv'` vs `'im'`, turbulent channel Re_b = 2800, 32×65×32 (very coarse), from noise to t = 200, average over 170–200 | both stable through transition. Re_τ 200.8 vs 202.1, centreline U⁺ 16.13 vs 16.10, u_rms⁺ peak 2.68 vs 2.67 (short average, coarse grid). The same cost per step on CPU; `div_max` of `'vv'` (explicit wall derivative) ≈ 5e-3 in the wall rows on this coarse grid, interior at round-off |
| `'vv'`, 3D with oblique gravity, two active scalars | identical on 1, 3 and 4 ranks and with the OpenACC build |
| `scal_form = 'skew'`, inviscid scalars (Pr = 1e10) in the coarse turbulent channel (32×65×32, Re_τ ≈ 180, tanh α_s = 3), t = 0–8 | ∫s² constant to 1% (explicit diffusion) and to 0.3% up to t = 30 (θ = 0.5). The advective and divergence forms grow by 10²–10⁵ and blow up. Skew-symmetric with the compact D1 instead of D1m also grows ×1000, which is why the skew form uses D1m |
| `scal_form = 'skew'`, Pr = 0.71, same flow | wall gradients agree with the advective form to 0.1–0.3% (truncation level on this coarse grid); identical on 1, 3 and 4 ranks and with the OpenACC build |
| diezDecomp transposes (`transpose_lib = 'diezdecomp'`, CPU build) | bit-identical `log.dat` and `stats.dat` to the MPI transposes on 1–4 ranks, 8 process grids including uneven splits; OpenACC host-fallback build agrees to round-off (divergence) |
| Single-precision transposes (`transpose_prec = 'single'`, MPI and diezDecomp, CPU and OpenACC builds) | identical on 1, 3 and 4 ranks (rounding is decomposition independent); MPI and diezDecomp bit-identical. TS wave (amplitude 1e-6): decay rate as with double to 5e-8 (relative). Turbulent channel 32×65×32 restarted from a developed field, t = 0–40: the trajectories separate slowly (relative difference of the kinetic energy 1e-7 at t = 18, 2e-5 at t = 40, chaotic growth). Statistics over t = 10–40 agree to all printed digits: Re_τ 201.87, U_c⁺ 16.057, u_rms⁺ 2.635, −uv⁺ 0.788. Divergence still ~1e-14 |
| Restart | 20 steps straight vs. 10 + restart + 10 (restarting on 3 instead of 2 ranks): bit-identical |
| OpenACC code path | built with `gfortran -fopenacc` (host fallback), with cuFFT emulated by FFTW using the same layout parameters: results identical to the CPU build |

Every step, at the start and after reading a restart file, all velocity and scalar coefficients are checked: a NaN or
Inf in a single coefficient on any rank stops the run (a max reduction alone can hide it; `tests/mms_run.sh finite`).

## Building

### CPU (any MPI + FFTW3)

```
make                     # or: make FC=mpiifx FFTW_INC=... FFTW_LIB="-L... -lfftw3"
```

### NVIDIA GPUs, e.g. NSC Arrhenius (GH200)

```
module load GPU/buildenv-nvhpc/25.9-cu13.0   # NVIDIA HPC SDK + CUDA-aware MPI; see `module avail buildenv`
./tools/build_cudecomp.sh                     # clones and builds cuDecomp (same revision as CaNS v4.2.0)
make CONFIG=configs/arrhenius.mk              # -acc -cuda -gpu=cc90, cuFFT, cuDecomp
```

`make GPU=1` without `CUDECOMP=1` uses the portable MPI_Alltoallv transposes on device buffers. This requires a
CUDA-aware MPI. Use it as a fallback if cuDecomp is not available.

**Transpose libraries.** Three are available, selected at run time with `transpose_lib` in `&parallel`:

| `transpose_lib` | build | notes |
|---|---|---|
| `'cudecomp'` | `CUDECOMP=1` | NVIDIA cuDecomp: autotunes the process grid and the backend (MPI, NCCL, NVSHMEM) |
| `'diezdecomp'` | `DIEZDECOMP=1`, after `./tools/get_diezdecomp.sh` | [diezDecomp](https://github.com/Rafael10Diez/diezDecomp) (Diez Sanhueza, Peeters & Costa, CPC 316 (2025) 109811): OpenACC packing, autotuned MPI_Isend/Irecv modes, data that stays on a rank is copied without MPI. Portable (NVIDIA, AMD, CPU). Needs CUDA-aware MPI on GPUs. The process grid is `pdims` (no grid autotuning) |
| `'mpi'` | always | MPI_Alltoallv, needs CUDA-aware MPI on GPUs |

`'auto'` (default) takes cuDecomp if built in, then diezDecomp, then MPI. Several can be built in at once, e.g.
`make CONFIG=configs/arrhenius.mk DIEZDECOMP=1`, so they can be compared with the same executable (and
`timing = .true.`).

**Single-precision transposes** (`transpose_prec = 'single'`, all three libraries): the data are rounded to single
precision only while they are moved between ranks. This halves the communication volume, which dominates the
time per step on several nodes. All arrays and all computations stay in double precision. The pressure solve and
the projection act on the double-precision state, so continuity still holds to round-off.

The rounding acts on each streamwise Fourier coefficient separately: the x-transform is done in double precision
before the data move. Small streamwise modes therefore keep their own relative precision: a TS wave of amplitude
1e-6 decays at the same rate as with double precision, to 5e-8. The exception is the streamwise-mean column
(kx = 0), where the mean profile U(y) and the spanwise modes are rounded together. Perturbations with kx = 0 that
are weaker than about 1e-6·U (e.g. initial streaks in receptivity or transient-growth studies) are then
contaminated, so use `'double'` for such cases. 3D field output (`iout_field`) also goes through the transposes.

diezDecomp transposes real arrays. HiCHAN's spectral data are complex, so the real and imaginary parts are stacked
along the axis that the transpose leaves in place (y for the x↔z-FFT transposes, kx for the z-FFT↔wall-normal
transposes). Each complex transpose is then one real transpose of the same data volume, plus one extra copy on the
GPU. The results are bit-identical to the MPI transposes (tested on 1–4 ranks with process grids 1×1, 2×1, 1×2,
3×1, 1×3, 2×2, 4×1 and 1×4, including uneven splits).

**Launching:** a correct start prints `number of MPI processes: N` with N equal to the number of Slurm tasks,
and the input namelist only once. If the log says `No PMIx server was reachable ... singletons will be started`,
the launcher does not match the MPI library: use `srun --mpi=pmix` or the `mpirun` of the MPI that HiCHAN was
built with (HiCHAN then also prints a warning).

**NCCL:** if the log shows `NET/OFI Couldn't create domain ... Function not implemented` and `Failed to
initialize any NET plugin` (then `cudecomp.cc:69 NCCL error (error code 5)`), NCCL's libfabric network plugin
does not work in the job environment. On one node set `NCCL_NET_PLUGIN=none` and `NCCL_NET=Socket`
(the GPUs communicate over NVLink); otherwise set `cudecomp_enable_nccl = .false.` or fix the plugin
configuration (see `examples/arrhenius_job.sh`). On Arrhenius the site sets `NCCL_NET_PLUGIN` (to its
`libnccl-net-ofi.so`) and `NCCL_NET="AWS Libfabric"` again in every task, after `srun` has copied the job's
environment, so `export` in the job script is not enough: set them on the `srun` line,
`srun --mpi=pmix env NCCL_NET_PLUGIN=none NCCL_NET=Socket $HICHAN/build/hichan` (as the job scripts do for one
node). On several nodes keep the site's settings: NCCL then uses the libfabric plugin over Slingshot (about
21 GB/s per GPU between two nodes, against 1.7 GB/s with `NCCL_NET=Socket`; measured with FDCHAN's
`examples/arrhenius_nccl_test.sh`). On one node Open MPI's libfabric (OFI) components crash in `MPI_Init`
(segmentation fault in `fi_fabric`): the job script sets `OMPI_MCA_btl=^ofi` and `OMPI_MCA_mtl=^ofi` for one-node
jobs only (between nodes MPI needs them).
`NCCL_DEBUG=INFO` shows the plugin that NCCL loads (`NET/Plugin: Plugin name set by env to ...`).

Run time: `export LD_LIBRARY_PATH=$PWD/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH`, one MPI rank per GPU
(4 per Arrhenius node). The process grid and the communication backend are autotuned by cuDecomp when
`pdims = 0,0` and `cudecomp_t_backend = 0`. See `examples/arrhenius_job.sh`.

**Note:** the GPU build could not be compiled or run where this code was written (no NVIDIA compiler or GPU was
available). The OpenACC directives were checked with `gfortran -fopenacc`, and the cuFFT branch was checked by
emulation. Build on Arrhenius and run `examples/ts_wave` and `examples/scalar_check` first: they finish in
seconds and check the GPU results against known values.

## Input (`input.nml`)

HiCHAN reads `input.nml` in the directory where it runs, or the file given as its first argument
(`hichan case2.nml`, e.g. several inputs in one run directory). Its standard output (set-up, log lines) is flushed
at once, so a job that is stopped loses nothing of it.

Performance tuning through the input file is described in [PERF.md](PERF.md).


**`examples/input_reference.nml`** lists every input item with its meaning, units and default value. Copy it as
the starting point for a new case. The input consists of Fortran namelists, one group per topic. `!` starts a
comment, items that are not given keep their defaults, and per-scalar items are written per index
(`pr(2) = 0.71`). At start-up HiCHAN prints a summary of the set-up.

| namelist | contents |
|---|---|
| `&grid` | `nx, nz` (Fourier modes, even), `ny` (points incl. walls), `lx, lz`, `grid_type` (`tanh`/`uniform`/`file`), `grid_alpha` (α_s of Eq. 41), `grid_file`, `fd_order` (4, 6 or 8), `y_closure` (`legacy`/`full_order`), `dealias` |
| `&physics` | `re` (U h/ν), `forcing` (`cfr`/`cpg`), `ubulk`, `dpdx`, `ns_method` (`im`: Lenaers et al. 2014, influence matrix; `vv`: velocity–vorticity, Lluesma-Rodríguez et al. 2021), `vv_neumann` (`explicit`/`compact`), `nl_form` (`rotational`/`advective`), `visc_theta` (0 = explicit, B.1; > 0 = implicit, B.2), `impl_maxit`, `impl_tol`, `pres_lu_stored` (pressure matrices factorised once at start-up, +40 B per point, +72 with `fd_order = 8`; see PERF.md) |
| `&time` | `nstep` (number of steps of this run, counted from the start or the restart step), `tmax`, `wall_time_max` (s), `fixed_dt`, `dt` (fixed dt, or the first step: default 1e-5), `dt_max`, `dt_growth` (max. growth of the adaptive dt per step, default 1.1), `cfl`, `cfl_visc` |
| `&init` | `init_type` (`laminar`/`noise`/`largescale`/`zero`/`zero_noise`/`mode`/`restart`; `zero`: fluid at rest, `zero_noise`: at rest plus the disturbance of `noise` with rms `init_amp`; with `forcing = 'cfr'` the flow rate is imposed from the first step on, use `forcing = 'cpg'`, `dpdx = 0` for a flow driven only by buoyancy), `init_amp`, `init_noise`, `ls_nmin`, `ls_nmax` (`largescale`: wavelengths L/ls_nmax … L/ls_nmin in x and z, plus small-scale noise), `init_seed`, `mode_file`, `mode_kx`, `mode_kz`, `restart_file`, `reset_time` |
| `&output` | `data_dir`, `iout_log`, `iout_stats`, `iout_save_stats`, `iout_restart`, `iout_field`, `tstats_start`, `stats_restart`, `iout_samples`, `tout_samples`, `tsamples_start`, `samples_dir` (time samples, see Output), `mode_log_kx`, `mode_log_kz`, `timing` (timers, report, time per step), `timing_sync` |
| `&scalars` | `nscal`; per scalar `pr(n)`, `scal_theta(n)`, `sbc_bot(n)`/`sbc_top(n)` (`D`/`N`), `sval_bot(n)`/`sval_top(n)`, `ssrc_const(n)`, `ssrc_u(n)`, `sinit(n)`; `scal_form` (`advective`/`divergence`/`skew`) |
| `&buoyancy` | `gravity` (direction, any orientation), `ri(n)` (Richardson number per scalar, 0 = passive) |
| `&parallel` | `pdims`, `transpose_lib` (`auto`/`cudecomp`/`diezdecomp`/`mpi`), `transpose_prec` (`double`/`single`), `cudecomp_t_backend`, `cudecomp_enable_nccl`, `cudecomp_enable_nvshmem`, `fft_2d` |

## Output (in `data_dir`)

* At start-up (stdout): the memory of the large arrays per rank, and with OpenACC the GPU memory in use after
  the initialisation. Memory requirements are explained in PERF.md (*Memory*).
* `log.dat`: step, t, Δt, bulk velocity, applied −dp/dx, τ_w, Re_τ, max |div u|, fluctuation energy, energy of
  one Fourier mode (`mode_log_kx, mode_log_kz`), and the wall gradients of each scalar.
  Time average of τ_w from a given time on (MATLAB/Octave):
  `r = mean_tauw('data/log.dat', 300, 'plot', true)` (time-weighted; handles restarts; error by batch means).
  It also averages the wall-normal gradient of every scalar at both walls, and writes all means with their
  standard errors to `utau.dat` (option `'outfile'`).
* `stats.dat`: time-averaged profiles, computed exactly in spectral space: U, V, W, ⟨u′u′⟩ … ⟨v′w′⟩, P, ⟨p′p′⟩,
  and per scalar S, ⟨s′s′⟩, ⟨u′s′⟩, ⟨v′s′⟩, ⟨w′s′⟩. `tools/plot_stats.py` converts them to wall units.
* `restart.bin` / `restart.hdr`: spectral fields (global `(nx/2, nz, ny)` complex arrays), independent of the
  number of ranks.
  They are written under temporary names and renamed only after every write succeeded, so a job that is killed
  while writing, or a full disk, leaves the previous restart file intact (a warning is printed). This needs room
  for two restart files for a moment.
* `restart.stats`: the accumulated sums of the statistics, written together with the restart file. A run started
  with `init_type = 'restart'` continues the same time average, so `stats.dat` covers the whole chain of jobs.
  Set `stats_restart = .false.` (or `reset_time = .true.`) to start the averaging anew.
* `samples/restart_t<time>.bin` / `.hdr` (with `iout_samples` or `tout_samples` in `&output`): restart files kept
  as time samples, e.g. `restart_t000123.4560` (the names sort in time; the same names as FDCHAN's samples). With
  `tout_samples` a sample is written at the first step at or after each multiple tsamples_start + k·tout_samples, and
  a restarted run continues with the next multiple (no duplicate at its start); `iout_samples` counts `istep`, which
  continues over restarts. Point `samples_dir` of a chain of jobs to one directory (default `<data_dir>/samples`).
  Each sample has the size of `restart.bin`: choose the interval with the disk quota in mind. Each sample also has
  its `.stats` file (the sums of the statistics at that time), so a restart from it continues the averages. Use
  them for restarts (`restart_file = 'data/samples/restart_t000123.4560'`) or for spectra (`rsspec` of the [converter_and_spectra](https://github.com/GeertBrethouwer/converter_and_spectra) repository).
* `fld_NNNNNNN_*.bin` + `.xmf`: physical fields on the dealiased grid, readable with ParaView/VisIt.
* With `timing = .true.` (in `&output`):
  * `timing_report.txt` (also printed at the end of the run): the wall-clock time spent in each part of the
    code: RK steps, nonlinear terms, time-step limit, velocity solve, scalar solves, FFTs, transposes, log,
    statistics and output files. For each part it gives the number of calls, the min/mean/max over the MPI
    ranks (load imbalance), the percentage of the time loop and the time per step. It also gives the
    distribution of the time per step (min/median/mean/max), the number of steps slower than 2× the median,
    and the 10 slowest steps with their breakdown.
  * `timing_steps.dat`: one line per time step. Columns: step, t, Δt, the wall-clock time of the step
    (slowest rank, fastest rank, mean), and the time of the step spent in FFTs incl. transposes, transposes
    alone, velocity solve, scalar solves and output (max over the ranks). Plot it with
    `plot_timing('data/timing_steps.dat')` (`tools/plot_timing.m`, MATLAB/Octave), which also lists the
    spikes.
  * `timing_sync = .true.` (default) makes every timer wait for the GPU, so that asynchronous GPU work is
    attributed to the right part. This costs a little (≈3% on CPU; on the GPU it removes some overlap of
    kernel launches). With `.false.` the parts are less exact, but the time per step stays exact. The
    results do not depend on the timing settings.

## 2D slices for MATLAB

`tools/restart_slices.py` reads `restart.hdr`/`restart.bin` and evaluates the Fourier series exactly, optionally
on a finer x–z grid. It writes xz-, xy- and yz-slices of u, v, w and all scalars to a MATLAB `.mat` file. It
reads the restart file through a memory map, one y-plane at a time, so large restart files are not loaded into
memory at once. `tools/plot_slices.m` plots them; it runs in MATLAB and GNU Octave.

```
python3 tools/restart_slices.py data/restart --yplus 15 --re 2800 --utau 0.0647 --z 1.0 --x 3.0 \
        --upsample 2 --fluct -o slices.mat          # or --y -0.9 0 (outer units); needs numpy, scipy
```
```matlab
addpath tools
plot_slices('slices.mat')                         % all fields
plot_slices('slices.mat', {'u','s1'}, 'save', true, 'clim', [-0.3 0.3])
S = load('slices.mat');   % x, y, z, xz_u (Nz x Nx x n_y), xy_u (ny x Nx), yz_u (ny x Nz), ...
```

With `--upsample 1.5` the slices coincide with the code's own 3D field output (dealiased grid); the two agree to
round-off (≤ 1e-15).

## What was taken from CaNS (and CaNS-EIGEN)

* GPU device binding per node-local rank, OpenACC data management with persistent device arrays, and all kernels
  on one async queue whose CUDA stream is shared with cuFFT and cuDecomp, so no host synchronisation is needed
  inside a time step.
* The cuDecomp set-up: autotuning of the process grid and of the transpose backend, axis-contiguous pencils
  (`transpose_axis_contiguous = [T,T,F]`), workspace from `cudecompMalloc` mapped with `acc_map_data`, and two
  grid descriptors with a shared process grid (here: the dealiased and non-dealiased grids).
* Batched cuFFT plans through the advanced data layout. The Makefile flags and the cuDecomp build follow CaNS.
* One thread per Fourier column with sequential wall-normal sweeps. This is CaNS' `gaussel_gpu` pattern,
  extended here to banded compact-scheme systems.
* diezDecomp (from the CaNS developers, used in their LUMI/Leonardo work) is available as an alternative transpose
  library; see *Transpose libraries* above.
* CaNS-EIGEN's GEMM-based eigen-projection solvers target second-order FD Poisson problems and were not adopted.
  The compact collocated D1² operator with influence-matrix wall conditions is strongly non-normal, so its
  numerical diagonalisation is less accurate than the O(Ny) banded factorisation of Sec. 4.1, which is cheap on
  GPUs. Only the CaNS infrastructure it shares (cuDecomp/cuFFT/OpenACC) is used.
