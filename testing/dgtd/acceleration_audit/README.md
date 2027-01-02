# DGTD acceleration audit for Cython/OpenMP, CUDA and Metal

See the [planar CUDA measurements](CUDA_PLANAR.md) for DGTD subgrids,
refinement pilots, matched broadband ports and SIBC convergence checks.

For the triangular solver on `dgtd_2d`, see the [Apple Silicon timings and accuracy checks](METAL_2D.md).

For the implemented CUDA paths, validation and timing data, see [CUDA results](CUDA_RESULTS.md). The audit below describes the earlier baseline.

The baseline audit covers `DGTD_subgrid` at `8e2eb63cdd92d3da987215c121f531f5e62bc7a2`. Measurements were made on CPU and CUDA. Metal coverage is based on source inspection, host-side checks and review of the Apple GPU tests.

The precision, field orders and diagnostics below describe that revision. For current settings, see the [standalone DGTD guide](../../../docs/source/DGTD.rst) (P1–P6, including mixed precision options) and the [DGTD subgrid guide](../../../docs/source/DGTD_subgrid.rst) (P1–P4).

The Maxwell field updates and time integrators already run on both GPUs. The main CUDA gaps are avoidable host transfers and CPU work for diagnostics. Kernel dispatch and CPU temporaries are additional candidates for profiling. Transfer and launch counts alone cannot predict the speedup of a complete model.

## Metal and CUDA consistency

**The two backends share the native DGTD model API and accelerate the main solver. They differ in precision, observation processing and internal method coverage.** This comparison covers standalone domains and DGTD regions in a Yee grid. It excludes unrelated features of the surrounding Yee solver.

### Public API

Use the same [scene objects](../../../gprMax/dgtd/user_objects.py#L485) and [solver settings](../../../gprMax/dgtd/user_objects.py#L206). With `backend="auto"`, select one device in [g.run](../../../gprMax/gprMax.py#L148). The [selector check](../../../gprMax/config.py#L367) counts every non-`None` value including `False`. Omit the unused keyword. The separate `subgrid=True` flag enables HSG and should be omitted for a DGTD region alone.

| Setting | NVIDIA CUDA | Apple Metal |
|---|---|---|
| Python call | `g.run(scenes=[scene], gpu=[0])` | `g.run(scenes=[scene], metal=True)` |
| Optional explicit `DGTDSolver` setting | `backend="cuda"` | `backend="metal"` |
| DG fields | Always FP64 | Always FP32 |
| Surrounding Yee grid | `gpu_precision="single"` by default, `"double"` also supported | Single precision only. [Double is rejected](../../../gprMax/config.py#L494). |
| Solved HDF5 `/dgtd` attributes | `backend="CUDA"`, no `field_precision` attribute | `backend="Metal"` and `field_precision="single"` |

Both backends accept P1–P4. The same validation selects RK4, AB3 or LTS-AB3 for a standalone domain and Verlet or LTS-Verlet for a coupled region. The respective defaults are LTS-AB3 and LTS-Verlet. Explicit selections must agree with the [standalone device](../../../gprMax/dgtd/standalone.py#L427) or the [Yee host](../../../gprMax/dgtd/user_objects.py#L475). Both [standalone](../../../gprMax/dgtd/standalone.py#L498) and [coupled](../../../gprMax/dgtd/runtime.py#L197) writers currently set the precision attribute only for Metal. Consumers should not infer the DG precision from the Yee dataset dtype.

### Internal API and GPU coverage

[CUDA](../../../gprMax/dgtd/backends.py#L112) and [Metal](../../../gprMax/dgtd/metal.py#L193) have eight matching method signatures for `zeros`, `buffer`, `maxwell`, `integrator`, `verlet_stage`, `matrix`, `add_edge_impulse` and `fields`. Both expose `ab_kernel` with different default block sizing and argument binding. Their storage contracts differ. PyCUDA returns a host copy on `get()` while [Metal's field view](../../../gprMax/dgtd/metal.py#L86) synchronizes and exposes shared memory. Metal's field methods include `interpolate_snapshot`, `bind_pilot`, `trace_dft` and `bind_surface_dft`. CUDA uses raw GPUArray objects and a separate surface DFT function. The absence of a method alone does not establish a missing GPU calculation.

| Operation | CUDA at this revision | Metal at this revision |
|---|---|---|
| Maxwell, five time integrators, bulk poles, walls, UPML and backing | GPU. Warp-tiled affine and separate mapped paths | GPU. Fused eligible affine cells and [split centered curls](../../../gprMax/dgtd/metal.py#L124) when no port backing is active |
| TF/SF, Yee exchange, port projections, rational networks | GPU interpolation, projection and update kernels. One thread per CSR row | GPU with [three sparse strategies](../../../gprMax/dgtd/metal.py#L453), including long-row reductions and packed short rows |
| Replay of the coupled inner advance | [CUDA Graphs](../../../gprMax/dgtd/runtime.py#L454) when supported, up to eight ticks per batch | [Indirect commands](../../../gprMax/dgtd/metal.py#L513) for at most 8,192 volume nodes, up to 16 ticks per batch |
| Snapshot interpolation | Full field read, then NumPy | [GPU interpolation](../../../gprMax/dgtd/metal_observations.py#L6), read selected values |
| P1 refinement indicators | Physical fields read at each pilot sample | [GPU accumulation](../../../gprMax/dgtd/metal_observations.py#L23), read scores for host ranking |
| Modal spectra and receiver/network convergence traces | [Read histories](../../../gprMax/dgtd/native_ports.py#L58) and transform on CPU | [GPU tile sums](../../../gprMax/dgtd/metal_observations.py#L69) combined on CPU with absolute phase |
| NTFF surface DFT | [GPU complex128 accumulation](../../../gprMax/dgtd/native_ntff.py#L174) in batches of up to 64 frequencies | [Compensated GPU complex64 accumulation](../../../gprMax/dgtd/spectrum.metal#L29) in batches of up to 64 frequencies |
| Love currents and angular integration | Host reconstruction and Cython or NumPy integration | [GPU reconstruction](../../../gprMax/dgtd/metal_observations.py#L135) and [tiled integration](../../../gprMax/dgtd/metal_observations.py#L171), host sum in FP64 |
| Field energy for convergence | GPU reduction, one scalar read | [GPU partial sums](../../../gprMax/dgtd/metal_observations.py#L47) with final CPU reduction |
| Recorded trace offset | [Signed 32-bit](../../../gprMax/dgtd/kernels.cu#L274) | [Unsigned 64-bit](../../../gprMax/dgtd/subgrid.metal#L195) |

Both replay paths exclude native ports and incident waves. Both still use the CPU for waveform preparation, [lumped-terminal spectra and surface convergence norms](../../../gprMax/dgtd/convergence.py#L131), final normalization, remeshing and file output. With Metal, a convergence check reads reconstructed currents even though far-field evaluation can consume them on the GPU. CUDA can improve on that by transferring only the reduced norms. No Metal shader change is required to close the CUDA gaps.

## CPU and CUDA optimization opportunities

1. **Use the configured OpenMP thread count for far-field integration.** [DGTD’s call](../../../gprMax/dgtd/native_ntff.py#L541) omits `nthreads`, so the [shared evaluator](../../../gprMax/ntff/equivalent_currents.py#L272) passes its default of one to an [existing parallel Cython loop](../../../gprMax/cython/ntff.pyx#L101). This affects CUDA runs too. Pass the configured host thread count through both DGTD paths. Check small and large sets of directions before choosing any serial cutoff.
2. **Keep NTFF convergence checks on the GPU.** [Surface accumulation](../../../gprMax/dgtd/native_ntff.py#L295) already uses CUDA. [Current reconstruction](../../../gprMax/dgtd/native_ntff.py#L318) downloads the entire accumulated complex spectrum, gathers nodal values, interpolates and takes cross products in NumPy. [Each convergence check](../../../gprMax/dgtd/convergence.py#L114) repeats this work when a surface is monitored. Retain the previous spectrum or currents on device, reduce weighted changes there and transfer only the small convergence statistics. Preserve the complex phase, frequency floor, time window and consecutive checks. Add batched CUDA far-field evaluation for many angles if output time warrants it.
3. **Reduce launch overhead for driven and local-step runs.** [CUDA Graph replay](../../../gprMax/dgtd/runtime.py#L454) currently covers the inner advance of a coupled region with no native ports or incident waves. A Yee-host source alone does not disable this path. [Standalone RK and AB](../../../gprMax/dgtd/standalone.py#L216) and [driven subgrids](../../../gprMax/dgtd/runtime.py#L488) dispatch actions from Python. Profile host launch gaps, batch material components and drive rows, and try graph replay for fixed schedules with a device time index. New replay paths must update the source time on every fine step and preserve startup and constrained-port sampling.
4. **Reduce snapshot and refinement traffic when those features are enabled.** Use the existing receiver projection pattern to interpolate selected snapshot cells and components before download. Keep one accumulated indicator per eligible pilot element on device, including curved-element mass weights. Transfer scores once for stable ranking and remeshing. Keep the complete standalone final field when it is needed for HDF5.
5. **Fill CPU gaps according to the workload.** For subgrids, benchmark a fused Cython/OpenMP sparse matrix product with optional bias and direct Yee gather/scatter. For scattering, prioritize the retarded TF/SF interpolation, indexed addition and surface DFT. For port-heavy cases, batch projections and lifts. NumPy and SciPy already use compiled routines, so benchmark against them and keep small operations serial when faster.

## CPU and CUDA execution map

| Operation | CPU path | CUDA path | Remaining work |
|---|---|---|---|
| P1–P4 Maxwell, affine and mapped tetrahedra | [Cython/OpenMP](../../../gprMax/cython/dgtd.pyx#L96) | [Tiled affine](../../../gprMax/dgtd/kernels.cu#L350) and [mapped kernels](../../../gprMax/dgtd/kernels.cu#L126) | Curved operator assembly runs on the host. Some dynamic-wall or mapped cases use separate kernels. |
| Standalone RK4, AB3, LTS-AB3 and coupled Verlet, LTS-Verlet | Compiled stage, predictor, history and indexed updates | Equivalent device kernels | Python [orchestrates the AB schedule](../../../gprMax/dgtd/lts.py#L435) and [RK stages](../../../gprMax/dgtd/rk4.py#L65). |
| Conductive and diagonal anisotropic bulk media, Debye, Lorentz and Drude poles | [Cython/OpenMP](../../../gprMax/cython/dgtd_bulk.pyx#L15) | [CUDA](../../../gprMax/dgtd/kernels.cu#L497) | [Separate launches for active components and tiers](../../../gprMax/dgtd/bulk.py#L306) can add overhead. |
| PEC, PMC, dynamic surface impedance, Cartesian UPML and waveguide backing | Compiled face, history and PML updates | Device kernels | [PML matrices](../../../gprMax/dgtd/native_pml.py#L93) and [wall maps](../../../gprMax/dgtd/verlet_walls.py#L37) are assembled on the CPU. The subgrid wall solve also uses backend sparse products. |
| Yee exchange, matching, edge impulses and receiver projections | [SciPy sparse products and NumPy indexing](../../../gprMax/dgtd/backends.py#L81) | [CSR, gather/scatter and addition kernels](../../../gprMax/dgtd/kernels.cu#L218) | CPU products allocate a temporary, apply bias and then copy. CUDA currently uses one thread per sparse row. |
| TF/SF plane waves | [NumPy and SciPy](../../../gprMax/dgtd/plane_wave.py#L284) | [Device interpolation, CSR and indexed lift](../../../gprMax/dgtd/plane_wave.py#L201) | CPU interpolation creates intermediate arrays for each stage. |
| Voltage, line, modal and network terminals | [SciPy/NumPy projection and lift](../../../gprMax/dgtd/native_ports.py#L66), [NumPy network update](../../../gprMax/dgtd/native_networks.py#L222) | [Projection, recording, lift and network kernels](../../../gprMax/dgtd/kernels.cu#L267) | Drive evaluation and [modal signal interpolation](../../../gprMax/dgtd/vector_port.py#L572) run on the host. Each CUDA network update uses one active thread per terminal launch. |
| NTFF and convergence | NumPy surface DFT, interpolation, field energy and spectral changes. Shared Cython far-field integration when installed | Surface DFT and [energy reduction](../../../gprMax/dgtd/convergence.py#L103) on device | Host work includes DFT weights, current reconstruction, port and receiver spectra, residuals, angular integration and normalization. |
| Snapshots and adaptive mesh pilot | NumPy interpolation and indicator accumulation | GPU field advance followed by host processing | [Snapshot](../../../gprMax/dgtd/field_monitors.py#L119) and [pilot](../../../gprMax/dgtd/refinement.py#L120) readbacks scale with field volume. |
| Mesh generation, mode solution, geometry, coupling and output | Gmsh, Python, NumPy and SciPy | Same host setup and output | [FEM eigensolves](../../../gprMax/dgtd/vector_modes.py#L405), [mode tracking](../../../gprMax/dgtd/port_tracking.py#L167), [curved metrics](../../../gprMax/dgtd/geometry.py#L203), [interface assembly](../../../gprMax/dgtd/coupling.py#L424) and [port spectra](../../../gprMax/dgtd/vector_port.py#L576) are separate from the timestep kernels. Measure setup and output separately for repeated studies. |

## What the measurements show

The checks used Python 3.13.15, PyCUDA 2025.1.2, Gmsh 4.15.2, NumPy 2.5.2, SciPy 1.18.1, an Intel Core i9-13900H and an NVIDIA GeForce RTX 4070 Laptop GPU. The scripts used the in-tree Cython extensions and compiled CUDA code via PyCUDA.

### Device transfers and dispatch

[The transfer check](trace_transfers.py) uses a 36-sample standalone LTS-AB3 case with a Debye material, voltage source, receiver, one-cell snapshot, two-frequency NTFF surface and one convergence check. It counts direct PyCUDA `GPUArray.get()` calls from DGTD modules. The snapshot agreed with the receiver at the same point and time. The two far-field components were finite.

| Operation | Calls | Bytes per call | What the host receives |
|---|---:|---:|---|
| P1 pilot indicators | 33 | 272,832 | Four nodes × six components × 1,421 physical elements |
| Final pilot validation | 1 | 272,832 | Full pilot state |
| P2 snapshot | 1 | 724,800 | Ten nodes × six components × 1,510 elements to write one 8-byte Ez value |
| Convergence energy | 1 | 8 | One scalar |
| Convergence receiver and terminal | 2 | 240 | Two histories of 30 new samples each |
| Convergence NTFF | 1 | 2,284,800 | Two frequencies × 71,400 complex double values |
| Final NTFF | 1 | 2,284,800 | Updated spectrum for output |
| Final receiver and terminal | 2 | 288 | Two histories of 36 samples each |
| Final production fields | 1 | 724,800 | Finite-value check and standalone field archive |

For this case, the production solve issued **4,095 calls through the DGTD CUDA launch wrapper**, including 1,242 bulk AB updates, 690 predictors, 438 AB advances and 434 tiled Maxwell calls. This count excludes kernels launched outside that wrapper, including the surface DFT and PyCUDA reductions. Launch counts identify work to profile. Timing data is required to attribute elapsed time.

The pilot copied 9,003,456 bytes for its 33 indicator samples alone. The pilot sample count is capped at 33. For an ordinary run with no snapshots, refinement or convergence checks, those three sources of traffic disappear. [Final standalone fields](../../../gprMax/dgtd/standalone.py#L238) are saved to the result file. [Coupled validation](../../../gprMax/dgtd/runtime.py#L471) checks the state, adjacent magnetic fields and histories in host chunks on completion.

### CPU sparse products

[The CPU check](trace_cpu_exchange.py) ran the 32-step coupled network regression with a 251-element P2 LTS-Verlet subgrid and 24 fine steps per Yee half-step. It counted 12,256 sparse products through [`OpenMP.matrix`](../../../gprMax/dgtd/backends.py#L81) and 225 calls to the Yee field transfer closures. The solver used SciPy products and NumPy indexing throughout those operations.

| Where the product was bound | Calls | Cumulative product output bytes |
|---|---:|---:|
| Subgrid interface and field sampling | 9,120 | 95,149,056 |
| Port projections | 1,568 | 12,544 |
| Network response | 1,568 | 12,544 |
| **Total** | **12,256** | **95,174,144** |

The byte count sums destination buffer sizes for each call. It estimates temporary product volume across the run. Peak memory and time spent in SciPy require separate measurements. For large interface products, test direct writes with an optional addend, including the case where the addend is the destination. For single-row port and network products, benchmark a serial dot product or a batch of rows to avoid starting an OpenMP team for each scalar.

### Far-field threading

[The isolated evaluator check](far_field_threads.py) computes five frequencies and 181 directions from 8,192 synthetic surface samples in double precision. Each configuration is warmed up once, then timed five times in alternating order. The median fell from **174.01 ms with the default one thread to 48.85 ms with four threads** (3.56×). All timed outputs were byte-identical. This measures far-field integration alone. Timings vary with hardware and concurrent CPU load.

### Choosing a target by workload

The repository's archived CUDA timings illustrate why workload matters. For the [P2/Q2 coupled sphere](../subgrid_pec_sphere/results/orders.csv), refinement took 41.55 s of 70.09 s elapsed, while the production loop took 9.72 s. Refinement includes the pilot solve, mesh generation and candidate preparation. The indicator transfers are one part of this cost. In the [P4/Q3 standalone sphere](../pec_sphere/results/orders.csv), the production loop took 1,004.18 s of 1,148.34 s. These are historical runs on a shared machine. No new sphere simulations were used for this audit.

## Shared feature limits

- The CPU and CUDA backends store fields in [double precision](../../../gprMax/dgtd/backends.py#L137). A single-precision [Yee host](../../../docs/source/DGTD_subgrid.rst#L40) changes the exchange type. It leaves the DG fields in double precision. Metal uses single precision for both grids.
- The [solver API](../../../gprMax/dgtd/user_objects.py#L206) allows P1–P4 fields and up to four time levels. [Geometry maps](../../../gprMax/dgtd/__init__.py#L32) allow degrees 1–3. [Convergence stopping](../../../gprMax/dgtd/user_objects.py#L365) belongs to standalone domains. [Time integrators](../../../gprMax/dgtd/user_objects.py#L516) are selected by region type.
- Native DGTD uses [Cartesian UPML](../../../gprMax/dgtd/standalone.py#L73). Explicit RIPML is unavailable. Native [source and output types](../../../gprMax/dgtd/user_objects.py#L485) form a specific subset of the Yee API. For example, a Yee-host Hertzian dipole can illuminate a subgrid, but there is no native DGTD Hertzian dipole declaration.
- [Coupling](../../../gprMax/scene.py#L395) requires one non-distributed CPU, CUDA or Metal grid. The [core operators](../../../gprMax/dgtd/operator.py#L174) have 32-bit index bounds. [CUDA CSR](../../../gprMax/dgtd/backends.py#L301) also checks its nonzero count.

## Verification

All four diagnostics ran successfully on `8e2eb63c` with OpenMP and CUDA. [The comparison script](compare_backends.py) uses a local double-precision CPU reference, checks equal mesh hashes and compares each observable separately. Each error below is the largest absolute difference divided by the reference peak for that observable. The table reports the worst observable in each case.

| Case | Outputs compared | Largest normalized difference |
|---|---|---:|
| Standalone LTS-AB3 | Pilot scores, receiver, feed voltage and current, snapshot, energy, complex far field, final E and H | 1.844 × 10⁻¹⁵ (snapshot) |
| Coupled LTS-Verlet, host source with broadband-phase matching | DG and Yee receivers, complex far field | 2.272 × 10⁻¹⁵ (far field) |
| Coupled LTS-Verlet, native network | Feed voltage, Yee receiver, complex far field, network current | 3.593 × 10⁻¹⁵ (network current) |

The GPU test selection passed 76 CUDA cases. All 58 Metal cases skipped on this Windows host. Its 98 warnings came from successful CUDA compilations and a pytest cache write restriction. A further 146 configuration, device-selection and host-side checks passed with one cache warning. The Apple GPU still needs an independent run for numerical verification. The earlier full regression result of 665 passing DGTD tests applies to `49044ef8` only.

## Reproducing the checks

Run these commands from the repository root with the project dependencies, pytest, Gmsh and the compiled Cython extensions available. The CUDA trace uses device 0 and needs PyCUDA and NVCC. On Windows, use a developer shell with MSVC on the path. Both trace scripts use fresh temporary directories.

```console
python testing/dgtd/acceleration_audit/compare_backends.py cuda
python testing/dgtd/acceleration_audit/trace_transfers.py
python testing/dgtd/acceleration_audit/trace_cpu_exchange.py
python testing/dgtd/acceleration_audit/far_field_threads.py
python -m pytest tests/dgtd -m gpu --gpu-device=0 -q -rs
python -m pytest tests/config/test_simulation_config.py tests/config/test_model_config.py tests/test_device_id_resolution.py tests/dgtd/test_dgtd_api.py::test_metal_subgrid_requires_matching_host tests/dgtd/test_dgtd.py::test_metal_sliced_projection_preserves_rows -q
```

On an Apple GPU, use `python testing/dgtd/acceleration_audit/compare_backends.py metal` for the same cases with FP32 device tolerances. For the full regression suite, run `python -m pytest tests/dgtd -q --gpu-device=0`. Check the skip summary for unavailable hardware.
