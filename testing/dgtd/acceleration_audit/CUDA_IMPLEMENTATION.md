# Implement DGTD acceleration on CUDA

This is the execution plan for Codex on the NVIDIA server. Implement and test the changes in the repository, starting from the `dgtd_audit` branch. The solver examined here is `8e2eb63cdd92d3da987215c121f531f5e62bc7a2`. Record the actual starting commit and inspect any intervening changes. The [audit](README.md) supplies baseline measurements and a map of the existing code.

## Scope and order

1. Keep the user-facing DGTD API portable and make CUDA precision explicit in output.
2. Bring CUDA up to Metal's coverage for snapshots, refinement, trace spectra, long recordings, equivalent currents and far fields. Implement these operations in double precision.
3. Add GPU capabilities beyond the current Metal path. Reduce convergence statistics and validation on device and extend graph replay to eligible time-dependent schedules.
4. Profile field updates and coupling. Keep specialized kernels where they improve measured performance.

The new capabilities concern acceleration of existing DGTD models. Keep the physics, mesh selection policy, time integrators and accepted source declarations stable. Explicit RIPML, native Yee dipoles, additional DG regions and distributed coupling would each require separate solver design and validation. Leave Metal shaders and its queue implementation unchanged. Shared Python code must continue to run with CPU-only, CUDA-only and Metal-only installations.

## Establish a server baseline

Use the repository's build instructions and existing environment where available. For a fresh supported Python environment, `python -m pip install -e ".[cuda]" pytest` installs gprMax with the CUDA extra and pytest. Check that Gmsh loads, NVCC and its host compiler work, and the Cython extensions import from this checkout. The examples below use visible CUDA device 0. Use the server's assigned GPU.

```console
git status --short --branch
git rev-parse HEAD
nvidia-smi
nvcc --version
python -m pytest tests/dgtd -m gpu --gpu-device=0 -q -rs
python testing/dgtd/acceleration_audit/compare_backends.py cuda
python testing/dgtd/acceleration_audit/trace_transfers.py
```

Record driver, toolkit, GPU, available memory, Python, PyCUDA, NumPy, SciPy, Gmsh, CPU thread count and build options. Separate compilation, setup, pilot, production, convergence, output and end-to-end time. Inspect skips explicitly. A missing CUDA toolchain can skip a GPU suite. Metal hardware skips are expected on an NVIDIA server.

## 1. Match the API and preserve precision

- Keep `g.run(scenes=[scene], gpu=[0])` and `g.run(scenes=[scene], metal=True)`. Retain `DGTDSolver(backend="auto")` and the explicit matching backend checks. Preserve the default LTS-AB3 for standalone and LTS-Verlet for coupled runs. No new public switch should be necessary to use accelerated observations.
- In [standalone output](../../../gprMax/dgtd/standalone.py#L498) and [coupled output](../../../gprMax/dgtd/runtime.py#L197), write `h5["dgtd"].attrs["field_precision"]` as `"double"` for CUDA and OpenMP, `"single"` for Metal. Prefer one shared helper. Preserve `backend`, HDF5 paths, units, field order, complex format, validity masks and existing dataset dtypes. A single-precision CUDA Yee grid still exchanges with FP64 DG fields. Test this mixed case.
- Keep [PyCUDA GPUArray](../../../gprMax/dgtd/backends.py#L137) storage and the existing launch wrapper. Add a small CUDA observation module and lazily compiled kernels. Bind operations per solver or per monitor, keeping every allocation and compiled module alive through its last launch. Avoid global patches to PyCUDA or module caches tied to a dead context. Check that a wheel includes any new kernel source.
- Match the behavior of the [Metal field operations](../../../gprMax/dgtd/metal.py#L103) and [observation routines](../../../gprMax/dgtd/metal_observations.py). Pass the selected implementation explicitly to the relevant consumers, or use a thin adapter confined to observation calls. A plain GPUArray loses custom behavior on views unless handled deliberately. Preserve slices, offsets, reshapes and raw `gpudata` for existing compute kernels. Exercise both `standalone._advance` and `DGTDRuntime`. Only use host fallbacks for known unsupported cases. Propagate compilation, numerical and unexpected device failures.

Use the same internal operations for the two GPU implementations. Keep these interfaces private. A CUDA-specific adapter can expose them without changing the global array type.

| Metal reference operation | CUDA result or behavior |
|---|---|
| `interpolate_snapshot(cells, weights, components)` | Requested samples as a host-owned FP64 array |
| `bind_pilot(pilot, impedance)` | Resident sums and a sampling callable, with a way to finalize before context release |
| `trace_dft(width, frequencies, dt, start, stop)` | Complex128 spectrum with absolute phase |
| `bind_surface_dft(indices, frequencies)` | A surface accumulator with record, current projection and evaluation methods. The second argument is the number of frequencies. |
| `bind_energy(lookup, mass, weights)` on the backend | Reuse the existing CUDA energy kernel and scalar reduction. If adding this hook, update the [energy dispatch](../../../gprMax/dgtd/convergence.py#L79) at the same time. Its current call convention depends on `gpudata`. |

## 2. Match Metal's observation coverage

### 2a. Interpolate snapshots on device

[FieldMonitors.sample](../../../gprMax/dgtd/field_monitors.py#L119) currently calls `fields.get()` before `FieldSnapshot.write` can select a device path. Move dispatch ahead of that copy. Keep the existing host locator and physical coordinates. Upload the cell indices, nodal weights and requested component order, then read the resident `(element, node, 6)` field. Return just `(components, points)` in the existing spatial order, tiled for large images. A negative cell index must yield NaN without reading that cell. Preserve both HDF5 and VTKHDF output and the original zero-based time.

**Acceptance.** Test P1–P4, curved and affine cells, reordered components, excluded points, multiple snapshots at one sample, standalone and coupled execution. Compare against CPU interpolation and a collocated receiver. The audit case needs one 8-byte Ez value at sample 15. There must be no 724,800-byte snapshot readback.

### 2b. Accumulate pilot indicators and finalize before CUDA cleanup

Bind the [P1 pilot](../../../gprMax/dgtd/refinement.py#L92) once per pass. Accumulate one FP64 sum per eligible cell at exactly the prescribed sample indices. Reproduce gradient and divergence, magnetic scaling by `Z0`, physical inverse Jacobians and the full normalized curved mass matrix. Exclude guide and PML cells. Preserve sample counts, `auto` selection, the FP64 uniformity threshold, stable ranking, budget rejection and fresh production fields.

**Lifetime constraint.** [Pilot.marks](../../../gprMax/dgtd/refinement.py#L152) runs after the simulation returns. [Standalone CUDA](../../../gprMax/dgtd/standalone.py#L280) has detached its context by then. [Coupled cleanup](../../../gprMax/solvers.py#L78) also releases the device. Copy the compact sums into host-owned storage at the last scheduled sample or explicitly finalize before teardown in both paths. Release bound device references while the context is current. Ranking must work after teardown, including repeated refinement and geometry reuse.

**Acceptance.** Check both indicators on mixed meshes, a uniform gradient, empty selections, rejected passes and a two-pass case. Compare scores, marked IDs and accepted mesh hashes with the CPU fixture. The traced pilot should replace 33 full reads totaling 9,003,456 bytes with a single score vector of at most 11,368 bytes for its 1,421 physical cells. Count final validation separately.

### 2c. Transform resident traces

Implement the equivalent of [trace_dft](../../../gprMax/dgtd/metal_observations.py#L69) for [_History.spectrum](../../../gprMax/dgtd/native_ports.py#L58). Process only `[start, stop)` with absolute phase `dt * exp(-2πi f j dt)` at sample `j`. Return complex128 in `(frequency, channel)` order. Bound tile scratch independently of total trace length. Avoid a dense frequencies-by-time phase array. Reuse this path for modal spectra, receiver checks and recorded network voltages and currents. Keep the existing final raw trace exports and their FFT-based terminal outputs.

**Acceptance.** Test a late nonzero start, empty interval, partial tiles, DC, cancellation, many channels and uneven frequency batches against `engineering_dft`. Use [the phase-offset fixture](../../../tests/dgtd/test_metal_observations.py#L83) with an FP64 reference. Verify modal S-parameters and validity masks under geometry reuse, including a CUDA counterpart to the [coupled two-port study](../../../tests/dgtd/test_probes_and_studies.py#L308). Convergence must read reduced spectra instead of the raw receiver history.

### 2d. Reconstruct Love currents and integrate far fields

Keep the existing [complex128 CUDA surface DFT](../../../gprMax/dgtd/native_ntff.py#L174) and its partial 64-bin batch handling. Connect a per-monitor object with `record(fields, coeff)`, `currents(surface)` and `evaluate(surface, directions)` to [the shared NTFF dispatch](../../../gprMax/dgtd/native_ntff.py#L295). Reuse interpolated currents across cuts and quadrature calls until a new sample invalidates them. Bound storage by tiling frequencies or points when the full projection would exceed the working budget.

- Match the CPU quadrature, `rows`, basis and normals. Use `J = n × H` and `M = −n × E`. Integrate with the existing origin, medium impedance and wave speed, positive spatial phase and the same complex far-zone prefactor. Return the Cartesian complex128 electric field with shape `(frequencies, directions, 3)`. Avoid allocating a directions-by-surface phase matrix.
- Let [NativeNTFF.write](../../../gprMax/dgtd/native_ntff.py#L471) keep its spherical projection, incident normalization, RCS, gain, directivity, efficiency and study logic. Materialize requested surface currents for `save_surface_dft=True`. Preserve nonfinite detection even when no raw surface output is requested.

**Acceptance.** Compare complex J, M, Eθ and Eφ, including phase, with CPU results. Cover 1, 64, 65 and 67 frequencies, DC, nonzero origin, multiple cuts, a partial direction batch, more than 1,024 points, omitted faces, active windows and saved versus unsaved surfaces. Check polarization, valid-power masks and finite scattering data on valid bins. Ordinary far-field output must avoid downloading the full nodal spectrum. In the transfer case this saves a 2,284,800-byte final read.

### 2e. Make long recordings safe

[CUDA history recording](../../../gprMax/dgtd/kernels.cu#L274) uses a signed 32-bit scalar offset. [Metal](../../../gprMax/dgtd/subgrid.metal#L195) already uses a 64-bit offset. Update the CUDA prepared signature and kernel together, including the addition of the channel index. Use wide arithmetic for history and spectrum offsets and checked, bounded launch dimensions. Retain existing field and mesh index constraints. Exercise offsets straddling 2³¹ with a tiny index-calculation test or mocked launch arguments, plus an ordinary multi-channel recording round trip. A huge allocation is unnecessary.

## 3. Add capabilities beyond the current Metal path

### 3a. Reduce convergence and validation on device

[ConvergenceMonitor](../../../gprMax/dgtd/convergence.py#L114) currently consumes full J and M arrays even on Metal. Add an optional CUDA reduction for each surface. Keep the previous checkpoint on device, either as currents or a compact nodal spectrum from which tiles can be reconstructed. Compute current, previous and difference norms **separately** for J and M at every frequency, weighted by surface area. Accumulate squared complex differences directly to preserve small changes. Return compact FP64 statistics and finite/excited flags. Feed these through the same stopping policy as CPU.

- Preserve first-check infinity, the per-channel band floor `max(1e-12 * band_peak, finfo(float).tiny)`, eligibility, peak energy, consecutive passes, stop sample, history datasets and output truncation. Keep the existing scalar CUDA energy reduction. A surface has just recorded sample `i` when the check runs, while complete terminal records stop at `i-1`. Keep this distinction.
- Extend resident trace reduction to lumped sources. Match [_Lumped](../../../gprMax/dgtd/native_ports.py#L404) for resistors, twice the incident generator voltage on transmission lines, and the free-rate correction, gate and pending sample for hard constraints. Preserve zero-duration final current sampling. Keep waveform construction on the host where appropriate. Transfer bounded drive blocks or transform prescribed signals separately.
- Add a finite-value reduction for the standalone pilot and [coupled final validation](../../../gprMax/dgtd/runtime.py#L471). Include boundary H and each existing history. Copy a status scalar and preserve the exception on invalid values. Standalone production must still write its complete `final_fields` dataset.

**Acceptance.** The trace case must avoid the 2,284,800-byte convergence read, the two raw 240-byte convergence reads and the full pilot validation read. Retain the final exported histories and production fields. Add repeated checkpoints with phase changes, weak bins, zeros, NaN/Inf injection, early stopping and a time-window finish. Compare energy, complex residuals, pass streaks and exact stop indices with CPU, including [all three standalone schemes](../../../tests/dgtd/test_convergence.py#L151).

### 3b. Extend graph replay safely

Keep the existing [coupled graph path](../../../gprMax/dgtd/runtime.py#L454) and its [direct fallback](../../../gprMax/dgtd/cuda_graph.py#L75). Profile CPU launch gaps first. Extend coverage incrementally, beginning with a fixed standalone RK step and post-startup whole AB schedules. Then handle a time-varying voltage drive and a coupled driven case. Implement only schedules whose inputs and state transitions replay correctly.

1. Warm up compilation and allocate buffers before capture. Route every captured launch through the capture stream. Keep sampling, convergence, file I/O and host synchronization outside captured intervals. Never advance beyond a possible stopping point.
2. Move variable time data into device counters or bounded precomputed drive tables. Preserve RK stage times, the two-span RK startup for AB, per-tier history saves, interval averages, local trace phases, hard-voltage constraints and wall history commits. For [coupled sources](../../../gprMax/dgtd/verlet.py#L9) preserve both magnetic half kicks, electric midpoint solves, network state and endpoint sample ownership.
3. Capture must leave Python clocks and pending samples unchanged. A replay does not execute Python closures. Exclude unconverted actions, including off-stream elementwise kernels and time-varying host coefficients. Bound graph size, handle tail intervals directly, release handles before teardown and invalidate on changes to allocations, mesh, schedule or study drive.

**Acceptance.** Compare forced replay with forced direct dispatch for at least two distinct drive samples and several replays, with a partial tail and a new study case. Check complete traces and final field, wall, pole and network states. Assert actual graph launches and test unsupported capture fallback. A kernel count alone cannot prove a speedup.

## 4. Optimize measured bottlenecks

Profile a representative standalone and coupled run before selecting kernels. The small audit case dispatched 4,095 calls through `CUDA._launch` during production. Bulk AB, predictors and AB advances accounted for 1,242, 690 and 438 respectively. These are counts from one mesh. Use synchronized timings and a GPU timeline to choose the work that matters on the server.

| Candidate | Experiment | Correctness checks |
|---|---|---|
| Sparse exchange and projections | Compare existing one-thread CSR with warp reductions for long rows and a sliced layout for many short rows. Use [Metal's selection](../../../gprMax/dgtd/metal.py#L453) as a starting point and measure CUDA thresholds including packing cost. | Empty and irregular rows, row permutation, optional bias including `bias is dst`, small port rows, both Yee precisions and all matching profiles |
| LTS and dispersive materials | Try one element index per full AB tier and groups of compatible material components. Keep cross-tier predictor and register logic. | Mixed strides, skipped levels, zero-step history saves, each pole type, diagonal anisotropy, conductive media and constrained gaps |
| Coupled Maxwell and backing | Compare the tiled CUDA kernel against [split centered curls](../../../gprMax/dgtd/metal.py#L124) for eligible meshes. Separately test a fused midpoint backing update with cell-local scratch. | Reversal and energy, mapped and affine elements, impedance walls, backing penalties, untouched rows and both Verlet schemes |
| Launch overhead and output | Batch compatible port lifts or independent networks where profiling supports it. Measure the host fallback with the configured OpenMP thread count for `evaluate_love_currents`. | Overlapping terminals, direct and replay modes, original summation conventions, small and large angle sets |

Do not assume Metal's thresholds or memory layout are optimal for CUDA. Keep a simple path for small workloads. Compare at fixed accuracy without changing precision, geometry, integration parameters, sample counts or requested outputs.

## 5. Verify and report

Use tests under [tests/dgtd](../../../tests/dgtd). Mirror relevant [Metal observation tests](../../../tests/dgtd/test_metal_observations.py) with the CUDA device fixture and independent CPU references. Add tests that fail on unintended bulk transfers, including slices and direct copies. Update [the transfer diagnostic](trace_transfers.py) if a new copy helper bypasses `GPUArray.get`. Distinguish graph capture, graph replay and kernel execution in measurements. Include a CPU-only import test and mocked selection where Apple hardware is absent.

```console
python -m pytest tests/dgtd -m "not gpu" -q
python -m pytest tests/dgtd -m gpu --gpu-device=0 -q -rs
python -m pytest tests/config/test_simulation_config.py tests/config/test_model_config.py tests/test_device_id_resolution.py -q
python testing/dgtd/acceleration_audit/compare_backends.py cuda
python testing/dgtd/acceleration_audit/trace_transfers.py
python testing/dgtd/acceleration_audit/trace_cpu_exchange.py
python testing/dgtd/acceleration_audit/far_field_threads.py
```

Use fresh output paths for every baseline, candidate and repeat. These commands illustrate two controlled benchmarks. Replace `RUN_ID` per trial. Also run the refinement workload without the pilot for a separate production comparison.

```console
python -m testing.dgtd.pec_sphere.run_dgtd --gpu 0 --order 2 --geometry-order 2 --integrator lts-ab3 --no-mesh-refinement --output runs/dgtd_cuda/RUN_ID/standalone
python -m testing.dgtd.subgrid_pec_sphere.run_dgtd --gpu 0 --order 2 --geometry-order 2 --integrator lts-verlet --mesh-refinement --output runs/dgtd_cuda/RUN_ID/coupled
```

- Compare the same server before and after. Include an observation-heavy case, a driven network or modal case and a field-only control. Use a warm-up and at least three timed repeats for practical cases. Report medians and spread, peak memory, transferred bytes and end-to-end time separately from device kernel times. Include an idle-device baseline and disclose any contention. Keep an optimization only when the benefit exceeds run variation on its intended workload and regressions elsewhere are controlled.
- Keep the repository's existing FP64 and mixed-precision tolerances. Report maximum errors by observable, mesh hashes, stop samples, validity masks, and all failed or skipped tests. A Metal run requires Apple hardware. Report it separately when available.
- Deliver focused code, tests, documentation updates and a short results table with commit IDs, commands and environment. Explain each remaining fallback and which optimization experiments were retained or dropped. Preserve old outputs and leave generated meshes, HDF5 files, profiler traces and compiler caches outside commits.
