# Performance tuning through the input file

Most of the cost of a time step is in the FFTs and the transposes between processes (and GPUs). After that come
the wall-normal banded solves, and finally statistics and I/O. The settings below are in rough order of impact.
The GPU-related advice is reasoning from the code's structure; it has not been measured on a GPU.

Every run prints `wall-clock time per time step` at the end, so you can compare settings with short runs
(a few hundred steps).

## 1. Fewer transforms per step

- **`nl_form = 'rotational'`** (default): 9 FFT+transpose pairs per RK stage for the velocity, against 15 for
  `'advective'`. That's about 40% fewer transforms, and it is also the more robust form.
- **Number of scalars:** each scalar adds 4 transforms per stage. With 2 scalars the transform count rises from
  9 to 17. With `scal_form = 'skew'` each scalar costs 8 transforms (2 scalars: 9 → 25). It is
  worth it when the scalars limit the stability; otherwise keep `'advective'`.
- **`dealias = .true.`:** keep it for DNS. Switching it off makes the physical grid 2.25× smaller, but brings back
  aliasing errors.

## 2. A larger time step

- **`cfl`:** RK3 is stable up to √3 ≈ 1.73. Going from 1.0 to 1.5 means a third fewer steps; around 1.5 still
  leaves some margin. `cfl_visc` (limit 2.51) can go up to about 2.
- **`rk_stages = 4`** (the 4-stage third-order RK3 of SIMSON). Its limits are √8 = 2.83 for `cfl` and 2.79 for
  `cfl_visc`, at 4/3 of the cost of a step.
  - **When advection sets dt:** 2.83/4 = 0.71 per stage against 1.73/3 = 0.58, so about 20 % less work per unit
    time. Use e.g. `cfl = 2.4`.
  - **When explicit diffusion sets dt:** 2.79/4 = 0.70 against 2.51/3 = 0.84, so 17 % more work. Keep 3 stages
    or use `visc_theta = 0.5`.
  - **Accuracy:** its error at the same dt is much smaller (MMS: 8× for the velocity; FDCHAN turbulent case:
    35–500×).
  - **With `ns_method = 'vv'`:** the viscous terms are Crank–Nicolson in each stage, which is 2nd order and less
    accurate than the Spalart–Moser–Rogers coefficients of the 3-stage scheme.
- **Wall resolution:** with explicit viscous terms the time-step limit scales with dy_wall². Clustering points
  more than needed at the wall costs a lot. Use `build/ygrid ny tanh alpha Re_tau` (`make ygrid`) to choose `ny`
  and `grid_alpha` for dy⁺_wall ≈ 0.5–1 and dy⁺_centre ≲ 5–9. For example, 193 points with α = 4 at Re_τ = 395
  gives 0.62 / 8.5.
- **`visc_theta`:** keep 0 (explicit) unless the viscous limit really sets dt.
  - On the coarse CPU test an implicit step cost about 1.6× an explicit one (6 iterations), so implicit only pays
    off if it allows a dt well over 1.6× larger.
  - That happens with very fine wall grids, low Re, or when the log shows dt well below what `cfl` would allow.
  - If you do use it, `impl_tol = 1e-10` instead of 1e-12 saves 1–2 of the ~6 iterations per substep, at the cost
    of a slightly larger divergence.
- **Scalars:** use `scal_theta = 0.5` for low Prandtl numbers (e.g. 0.025, liquid metals). Otherwise the scalar
  diffusion limit dominates dt. For Pr ≳ 0.7, `scal_theta = 0` (explicit) is cheaper and doesn't reduce dt.
  Dirichlet walls are cheaper than Neumann walls (fewer solves per step).
- **`fixed_dt = .false.`**, with a sensible `dt_max`.

## 2b. `fd_order = 8`: fewer wall-normal points

The 8th-order scheme has 4th-order wall closures instead of 3rd-order ones, and these set the accuracy of the
pressure step. The manufactured-solution test (tests/README_MMS.md) gives:

| quantity, ny = 129 | `fd_order = 6` | `fd_order = 8` |
|---|---|---|
| pressure step (velocity) | 2.6e-7, 4th order | 8.6e-9, 5th order |
| forced time-dependent run, error of v | 2.7e-7, 4th order | 9.2e-9, 5th order |

TS wave (Re = 5000), error of ω_i:

| ny | `fd_order = 6` | `fd_order = 8` |
|---|---|---|
| 65 | 3.4e-7 | 1.5e-7 |
| 97 | | 2.1e-9 |

Cost on one CPU core (64 × 129 × 64, one scalar): 18–26 % more per step.

- **Pressure step:** +50 %. The band of B1 ± k A1 grows from 3 to 4 because of the 5-point wall row.
- **Implicit scalar solves:** +45 %. The band of the D2 matrices grows from 3 to 5.
- **Nonlinear part:** +5–10 %.

On GPUs, where the transposes dominate, the step costs relatively less extra. The U factors of the banded solves
take 8 bytes more per grid point, for all orders (`nbw` = 5).

## 3. Grid sizes that suit the FFTs and the parallel split

- The FFT lengths are 3·nx/2 and 3·nz/2. Choose `nx` and `nz` so these contain only factors 2, 3 and 5:
  - good: 128 → 192, 192 → 288, 256 → 384
  - poor: 130 → 195 = 3·5·13
- `nx/2`, `nz` and `ny` should divide evenly by the process grid, so every GPU gets the same amount of work.

## 4. Parallel settings (`&parallel`) and the number of GPUs

- **Use fewer GPUs for small cases.** Memory is about 330 bytes per grid point (see *Memory* below), so even the
  Re_τ = 395 case (256×193×192, about 4 GB) fits on one 96 GB GH200.
  - The wall-normal solves use one GPU thread per Fourier mode pair, (nx/2)·nz in total. With 128×128 modes that
    is only 8192 threads; split over 4 GPUs, each GPU is far from fully used, and the transposes over NVLink add
    cost.
  - Try 1, 2 and 4 GPUs and keep the setting with the best time per step, or the best cost per simulated time.
- **Process grid.** On one node, `pdims = 4, 1` keeps all transposes on the node's GPU links. On several nodes,
  keep the first dimension (`p1`) at 4 or less, so the larger transposes on the dealiased grid stay within a node.
  Use `pdims = 0, 0` first to see what cuDecomp's autotuner chooses.
- **Communication backend.**
  - `cudecomp_enable_nccl = .true.` once NCCL works in the job environment (see the NCCL note in the README);
    NCCL is usually fastest over NVLink.
  - NVSHMEM is only an option if cuDecomp was built with `NVSHMEM=1`.
  - After the first run, set `cudecomp_t_backend` to the backend the autotuner reported (e.g. 4 for NCCL) to skip
    the autotuning at start-up.

- **Transpose library** (`transpose_lib`, see the README). With `timing = .true.` the line
  `transposes (communication)` of the timing report compares cuDecomp, diezDecomp and MPI directly; build with
  `CUDECOMP=1 DIEZDECOMP=1` to have all three in one executable.
- **`transpose_prec = 'single'`** halves the data sent in every transpose; on several nodes the transposes take
  most of the time per step, so this can be the largest single gain. Accuracy: see the README. On one CPU node
  (where the transposes are mostly local memory copies) the gain was only 8%; on GPUs connected by the network,
  measure it with `timing = .true.`.
- **`fft_2d = .true.`** (only with `pdims = 1, P`, slabs in y): x and z are then both local before the
  transpose to wall-normal pencils, and one batched 2D FFT replaces the two 1D FFTs, the local transpose between
  them and one copy. The results agree with the 1D path to round-off (CPU test). It is off by default because it
  has not been run on a GPU: check it once with `examples/ts_wave`, then compare the time per step with
  `timing = .true.`.
- **`tr_overlap = .true.`** overlaps the network transposes with the FFTs and products of the nonlinear terms:
  while one field goes over the network, the GPU transforms the previous one. Results are identical to
  `tr_overlap = .false.` (the same operations in the same order; checked on the CPU in 6 configurations).
  - How: the y↔z transposes (grid B) run on OpenACC queues 2 and 3 in turn, everything else on queue 1. Each
    transpose waits for the previous one, so the NCCL calls stay in the same order on all ranks. Two buffer
    slots, a second cuDecomp workspace for grid B, and the cuFFT work area set to the slot being transformed.
  - When: cuDecomp with slabs `pdims = 1, P` (the grid-A transposes are then local copies, never on the network
    at the same time), `nl_form = 'rotational'` and `scal_form = 'advective'`. In other cases the pipelined order
    is run without overlap (MPI, diezDecomp, `p1 > 1`), or the usual code (other forms); a note at start-up says so.
  - Memory: one more transpose buffer and the grid-B workspace, about 3–4 GB per GPU at 2560 × 385 × 1920 on 12
    GPUs (see the memory report).
  - Gain: at most the time of the work that can run during the transposes, i.e. the FFTs and products of the
    nonlinear terms (about 0.4 of 3.1 s per step in the production case with 12 GPUs, where the transposes take
    2.2 s); NCCL also uses some of the GPU. Expect 5–15 %, more together with `transpose_prec = 'single'` (which
    halves the 2.2 s). With `timing = .true.` the nonlinear transforms are timed as a whole (`FFTs incl.
    transposes`); the `transposes` line no longer contains them, since they overlap with other work.
  - Own cuDecomp handle (`tr_overlap_handle = .true.`, default): the overlapped transposes use a second cuDecomp
    handle with the same grid B (process grid and backend as autotuned for the first), so they have their own
    NCCL communicator and cuDecomp's internal streams and events are not shared with queue 1. With one handle
    for everything (`tr_overlap_handle = .false.`) the first GPU test (job 5871841, 12 GPUs) hung right after
    the initialisation. Costs one more NCCL communicator (some 100 MB per GPU).
  - Diagnostics: `tr_overlap_serial = .true.` runs the same code (queues, buffers, cuDecomp calls), but every
    transpose is waited for at once, so nothing overlaps; `tr_debug = 1` makes rank 0 print each pipeline call
    (start, finish, launch, sync, compute_dt) of the first steps at once, `tr_debug = 2` also waits for the GPU
    after each call, so the last line shows where a run hangs. HiCHAN's standard output is flushed after the
    set-up and every log line.
  - Test: `examples/arrhenius_overlap_test.sh` runs a production case six times from its restart file (as is;
    `tr_overlap` with `tr_overlap_serial` and `tr_debug = 2`; `tr_overlap`; `tr_overlap` with one handle;
    `transpose_prec = 'single'`; `tr_overlap` with single), each with its own time limit (`TLIM`), checks that
    the overlap gives identical results and prints the time per step, and for a run that did not finish the
    last pipeline call.
- **Slab decompositions** (one of `p1`, `p2` equal to 1) halve the communication: one of the two transposes of
  every FFT becomes a local copy. That copy is done without MPI by cuDecomp and diezDecomp, and through
  MPI_Alltoallv on a one-rank communicator by `'mpi'`.
  - `pdims = 1, P` communicates only the z-FFT ↔ wall-normal transposes. These carry the non-dealiased data
    (nz instead of 3nz/2), so they move ⅓ less data than `pdims = P, 1`. It needs P ≤ min(nz, ny).
  - `pdims = P, 1` needs P ≤ nx/2.
  - Diez Sanhueza et al. (CPC 2025) find slabs the fastest choice up to the GPU counts at which they still fit,
    and 2D grids with few partitions in one direction (e.g. 2 × 512) the best beyond that. Measure on your case:
    the inter-node links decide.

## Memory

At start-up HiCHAN prints the memory of its large arrays per rank (max over the ranks), before allocating them,
and with OpenACC also the GPU memory actually used after the initialisation. Per Fourier grid point
(N = nx·ny·nz, 3/2 dealiasing), the memory in bytes is:

| arrays | bytes per point |
|---|---|
| spectral fields u, v, w, N, N_old, 2 work arrays (11 × 8 B) | 88 |
| per scalar: s, N, N_old | 24 |
| physical fields on the dealiased grid, 7 × 18 B (`rotational`); 5 × 18 B with `nl_form = 'advective'` | 126 (90) |
| wall-normal solver work arrays | 48 |
| FFT buffers (shared between stages; also the cuFFT work area) | 30 |
| transpose buffers (MPI or diezDecomp; cuDecomp similar, printed at start-up) | 24 (12 with `transpose_prec = 'single'`; cuDecomp single: about the same as double, because of staging arrays) |
| implicit viscous terms (`visc_theta > 0`) / `'vv'` | +24 / +32 |
| stored pressure factors (`pres_lu_stored = .true.`, the default; not with `'vv'`) | +40 (`fd_order` 4, 6), +72 (8) |
| `fd_order = 8`: wider band in the solver work arrays | +8 |

Explicit, rotational form, one scalar: about 330 bytes per point with `pres_lu_stored = .false.`, 370 with the
default `.true.`, plus the CUDA/NCCL/MPI context (1–2 GB per GPU).
Example: 2560 × 385 × 1920 with one scalar: 1.89·10⁹ points × 332 B ≈ 630 GB, i.e. ≈ 79 GB per GPU on 8 GH200s
(96 GB each). With the stored pressure factors it is 1.89·10⁹ × 372 B ≈ 703 GB, ≈ 88 GB per GPU: on 8 GPUs
that leaves little margin for the CUDA/MPI context, so check the memory report at start-up and set
`pres_lu_stored = .false.` if it is too tight; on 16 GPUs (≈ 44 GB per GPU) keep the default. The factors are
sized by the actual band of B1 (±2 for `fd_order` 4 and 6, ±4 for 8).

**`pres_lu_stored`** (`&physics`): the matrices B1 ± k A1 of the pressure step depend only on k, so by default they
are factorised once at start-up instead of four times per wavenumber pair and RK substep. Results are bitwise
identical. On one CPU core the pressure step was 19 % faster (64 × 129 × 64); measure the gain on the GPU with
`timing = .true.` (line `velocity solve`).

Up to version 7d129bc the four FFT buffers were separate (50 instead of 30 B per point) and every cuFFT plan
allocated its own work area (up to ~6 B per point per plan). That made this example ≈ 84 GB of arrays per GPU
plus cuFFT work areas and context: more than the ≈ 95 GB available.

If a case does not fit:
- use more GPUs (the memory per GPU falls as 1/number of GPUs);
- `nl_form = 'advective'` saves 36 B per point, but needs 15 instead of 9 velocity FFTs per RK stage;
- every extra scalar costs 24 B per point.

## 5. Output and diagnostics

- **Measure first:** `timing = .true.` in `&output` prints where the time goes (FFTs, transposes, solves,
  output; min/max over the ranks shows load imbalance) and writes the time of every step to
  `timing_steps.dat`. `tools/plot_timing.m` plots it and lists spikes, e.g. from restart writes, slow
  nodes or network contention. For production runs switch it off, or set `timing_sync = .false.`.

- **`iout_stats`:** every sample computes 11 + 5·nscal statistics profiles, each with a host synchronisation and
  an MPI reduction. Successive steps are strongly correlated anyway, so 50–100 is as useful as 20 and cheaper.
- **`iout_log`:** every log line computes the divergence (an extra derivative pass and global reductions).
  100–500 is enough.
- **`iout_field`:** 3D field output is expensive (one inverse transform plus a large write per field). Use it
  rarely, or use `tools/restart_slices.py` on restart files afterwards.
- **`iout_restart`:** every few hours of wall time. Set `wall_time_max` so the final restart is written before
  the job ends.
- **`mode_log_kx = -1`** unless needed.

## Options from Diez Sanhueza, Peeters & Costa (CPC 316, 2025) and their status in HiCHAN

| idea in the paper | status in HiCHAN |
|---|---|
| diezDecomp transposes, with local copies instead of MPI | available: `transpose_lib = 'diezdecomp'` |
| keep the number of partitions of the wall-normal direction small (p2 here), or use slabs | `pdims`, see section 4 |
| P-TDMA: distributed wall-normal tridiagonal solves (cyclic reduction plus a reduced system), which remove the transposes to wall-normal pencils | not implemented. In HiCHAN the wall-normal operators are compact (tridiagonal A and banded B up to ±3) with influence-matrix wall conditions, which couple both walls and use dense first and last rows of D1. A distributed version needs a banded (SPIKE/block cyclic reduction) solver and global wall couplings. The paper gains 1.5× per step at 1024 GPUs, but for slab grids, the natural choice at moderate GPU counts, these transposes are already local. Worth it only for very large runs |
| splitting the implicit solves into a set-up part and a run-time part | already done in this form: the influence matrices and the implicit 6×6/2×2 corrections are cached per wavenumber (and RK substep), and the banded factorisations are rebuilt on the fly from a few shared coefficient rows. Storing per-column factors would increase memory traffic on the GPU |
| direct x↔z transposes for the implicit 1D diffusion | not applicable: HiCHAN always needs the intermediate z-FFT pencil |

## CaNS v4.3.0 (and v4.1/4.2) and HiCHAN

| CaNS | HiCHAN |
|---|---|
| periodic-z Poisson solver: auxiliary solution of the periodic tridiagonal systems computed once and reused | the same idea is in place: `pres_lu_stored` factorises the pressure matrices once at start-up |
| restart files written under temporary names and renamed when complete; aborted runs do not overwrite the last restart | in place (restart files and `restart.stats`) |
| wall-clock limit stops all tasks at the same time step | in place (`wall_time_max`, decided on rank 0 and broadcast) |
| output periods in physical time (`tout*`, `tsave`) | for the time samples (`tout_samples`); log, statistics and restart files are still in steps |
| bulk forcing balancing the wall shear exactly over each substage | constant flow rate is imposed exactly every substage (`forcing = 'cfr'`) |
| selective halo exchanges (v4.1: 19 fewer per RK stage), kernel fusion | not applicable: HiCHAN is spectral in x and z and has no halos |
| hipDecomp (AMD GPUs) | not needed on Arrhenius (NVIDIA) |
| diezDecomp, cuDecomp updates | diezDecomp is available (`transpose_lib = 'diezdecomp'`, build with `DIEZDECOMP=1`). It moves the same data as cuDecomp, so on the network-bound production case it can only gain through fewer copies; it uses MPI, which was 2–4× slower than NCCL in cuDecomp's autotuning on Arrhenius. Worth one timing run, not more |

## Not in the input file

Compiler flags (`-O3 -fast -gpu=cc90` in `configs/arrhenius.mk`) and binding each rank to its own GPU and Grace
CPU in the job script also matter, and are already set up.
