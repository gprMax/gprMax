# CUDA DGTD implementation and measurements

The starting branch was `dgtd_audit` at `c7566cf6`. The only changes since the audited solver at `8e2eb63c` were the six files in this audit directory. The last solver changes are at `b97a615b` and the reproduction tools at `71b8167e`. The OpenMP and CUDA DG fields are double precision. A single-precision Yee grid still exchanges with double-precision DG fields. Metal remains single precision. No input option, spatial matching profile, time integrator, CFL limit or refinement policy changed.

## Results on a TITAN RTX

Times are seconds, with the median and [minimum, maximum] of three measured runs after warm-up. The [individual trials](cuda_timings.csv) include mesh SHA-256, sample count, peak-normalized differences and additional phase times. Timings exclude profiling. Both coupled timing fixtures use the full Yee Courant limit. Sphere runs use the supplied P2/Q2 production settings, with the default DG Courant parameters of 0.25 for LTS-AB3 and 0.75 for LTS-Verlet. The DG substep and the Yee Courant number refer to different clocks.

| Workload | Loop before | Loop after | End to end before | End to end after |
|---|---:|---:|---:|---:|
| 36 samples, pilot, snapshot, convergence, saved currents | 0.422 [0.415, 0.429] | 0.398 [0.396, 0.402] | 5.470 [5.320, 5.681] | 5.278 [5.247, 5.343] |
| 36 samples, feed and receiver control | 0.0315 [0.0311, 0.0320] | 0.0281 [0.0275, 0.0282] | 1.838 [1.834, 1.843] | 1.807 [1.772, 1.877] |
| 32 Yee steps, driven network | 0.477 [0.474, 0.609] | 0.333 [0.333, 0.334] | 1.875 [1.861, 2.059] | 1.809 [1.751, 1.876] |
| 32 Yee steps, exterior source | 0.291 [0.289, 0.350] | 0.259 [0.259, 0.262] | 1.708 [1.697, 1.784] | 1.711 [1.673, 1.796] |
| 36 samples, 5 frequencies, 181 directions, unsaved currents | 0.155 [0.154, 0.161] | 0.146 [0.146, 0.149] | 4.329 [4.315, 4.532] | 2.336 [2.291, 3.200] |
| Standalone PEC sphere, 5,724 cells, 2,728 samples | 7.545 [7.533, 7.549] | 7.516 [7.490, 7.521] | 11.823 [11.786, 11.825] | 11.266 [11.192, 11.295] |
| Coupled PEC sphere, refined, 1,379 cells, 334 samples | 2.770 [2.769, 2.792] | 2.730 [2.715, 2.800] | 36.962 [36.444, 37.171] | 38.796 [37.275, 40.175] |
| Coupled PEC sphere, no pilot, 334 samples | 2.789 [2.754, 2.793] | 2.726 [2.706, 2.761] | 14.066 [13.902, 14.861] | 13.961 [13.781, 14.564] |

The clearest end-to-end gain was **1.85×** for the 181-direction cut. Its NTFF write fell from 846 to 13.9 ms (60.7×). The driven network loop was **1.43×** faster. Small end-to-end differences with overlapping ranges are inconclusive. Setup and other host work dominate the short fixtures.

The refined sphere ran **5.0% slower overall** in the paired measurements. Its pilot took 12.18 → 12.77 s. Median time outside the pilot and production loop was 21.77 → 23.22 s. Separate warm `cProfile` runs spent 40.35 of 45.64 s in DG preparation before and 40.53 of 45.76 s after, including 14.05 → 15.09 s in coupling sample construction and 6.08 → 6.09 s in cross-mass assembly. These CPU paths are unchanged. Profiling adds overhead and does not establish a cause for the wall-time difference. A separate batch with all baseline trials first also showed a slowdown (35.91 → 38.47 s). Both series are in the CSV. The paired runs alternated the order of the two revisions between rounds. One separate-batch pilot overlapped a kernel experiment on the same card, so use the paired series for comparisons.

### Phase boundaries and memory

The audit timer synchronizes CUDA at method boundaries. `wall` covers the fixture including meshing, compilation, setup, simulation and output. Standalone `loop` is the HDF5 time-loop timer including the final field read. Coupled `loop` times `Solver._solve`, including finalization. Sphere times come from the simulation completion log, standalone HDF5 timer and coupled solve log. Process startup and post-run analysis are excluded. The phase counters overlap. For example, `convergence` is part of the loop and `advance` includes standalone binding, loop and output.

- For the saved-current case the standalone pilot advance fell from 164 to 136 ms, convergence from 268 to 246 ms and NTFF write from 37.6 to 12.6 ms. Production advance took 1.068 → 1.030 s. Median remaining setup and other work outside the two advances was about 4 s.
- In a separate cold-cache trial of the same case, PyCUDA compiler calls took 6.76 → 7.68 s and wall time was 12.76 → 14.14 s. New lazy kernels have a first-use cost. Warm compiler calls, including cache lookup and preprocessing, took 593 → 597 ms per observed case.
- The CSV `peak_used` is the maximum **device-wide** used bytes sampled at timer boundaries. The table below also reports peak live dynamic device allocation bytes from Nsight allocation and deallocation events within each CUDA context. It excludes driver/context overhead and static storage. Keeping the previous spectrum for convergence and caching projected currents costs memory.

| Context | Live device bytes before → after | Host to device bytes | Device to host bytes | Kernel time in ms | Median inter-kernel gap in µs |
|---|---:|---:|---:|---:|---:|
| P1 pilot | 1,510,016 → 1,635,552 | 580,416 → 694,656 | 9,217,536 → 11,300 | 8.07 → 7.59 | 8.05 → 0.32 |
| Saved-current production | 9,151,992 → 17,200,764 | 1,680,224 → 3,950,420 | 6,021,224 → 4,220,280 | 29.09 → 27.07 | 8.62 → 0.45 |
| Field control | 6,429,644 → 6,151,672 | 1,315,252 → 1,037,280 | 725,856 → 725,856 | 28.55 → 24.95 | 3.14 → 0.45 |
| Driven network | 4,307,044 → 5,027,692 | 3,483,404 → 3,928,396 | 256,396 → 277,732 | 177.27 → 187.22 | 6.88 → 0.42 |
| Exterior source | 6,322,372 → 7,000,008 | 5,481,708 → 5,883,688 | 256,108 → 277,476 | 202.83 → 169.20 | 0.32 → 0.42 |
| 181-direction cut | 12,427,244 → 23,479,856 | 1,600,852 → 3,874,988 | 6,437,856 → 769,300 | 29.48 → 33.79 | 3.55 → 0.45 |

These are separate single-run Nsight Systems traces with graph nodes visible. Sum of kernel durations excludes host launch gaps. The network loop improved despite a slight increase in kernel time. On the unchanged `compare_backends.py cuda` regression workload, summed kernel time was 357.1 → 311.2 ms, CSR time was 112.7 → 65.1 ms, and the P2 Maxwell tile accounted for 49.3% of the final kernel time. That diagnostic retains the older network fixture's smaller Yee step to reproduce the original subcycle schedule. The time comparisons in the main table use the production step.

### What moved to the GPU

- `4775f066` and `b97a615b` write `dgtd.field_precision` independently of the Yee dtype, widen recording offsets and guard launch and history bounds.
- `585a9f86` interpolates requested snapshot points, accumulates P1 indicators, checks finite fields, and transforms completed resident traces including lumped terminals. The last pilot sample copies the scores before context teardown. Geometry search, waveform construction, ranking, work budgets and remeshing remain on the host.
- `b7c3f2bc` projects complex Love currents, integrates Cartesian far fields and reduces separate area-weighted J and M norms on CUDA. It differences complex vectors directly. The existing scalar energy kernel and stopping policy remain in use. The projection cache holds one tile of up to 262,144 frequency-point pairs. Large surfaces can need reprojection on another cut. The nodal DFT and a previous checkpoint still scale with surface size and frequency count. CPU and Metal retain their own paths. Host integration receives the configured OpenMP thread count.
- `2a7ba6b4` replays complete standalone steps after AB startup and eligible driven coupled intervals. Inputs use bounded drive tables of up to 256 launches. Sampling and stop decisions stay outside the graph. Standalone hard drives, networks, modal ports, incident waves and schedules above 64 fine ticks remain direct. Coupled unconverted sources and hard constraints also stay direct. Graphs above 8,192 recorded launches, oversized drive rows, unsupported driver capture or too few remaining driven steps use direct dispatch. Unexpected errors propagate.
- `08627759` adds a warp per long sparse row for at least 32 rows averaging at least 64 entries within launch limits, one element index per large full AB tier (at least 65,536 field entries), and groups independent RK/AB components with identical constitutive coefficients. Cross-tier registers, small reductions and constrained Verlet material solves keep their original algorithms. Long-row summation order can change the last few bits.

For the local 36-sample mesh the pilot has 1,412 physical elements and production has 1,511. The 33 full pilot reads became one 11,296-byte score vector plus a 4-byte validation flag. The snapshot at sample 15 reads 8 bytes instead of 725,280. The two 240-byte history reads became three 32-byte spectra. Surface convergence returns 96 bytes of norms plus a 4-byte validity flag. The 2,284,800-byte checkpoint copy is device to device. Ordinary output returns 192 bytes of Cartesian fields and a status flag. Explicitly saving J and M requires 3,494,016 additional bytes on this mesh, more than downloading its nodal DFT. The required final fields and raw histories remain 725,280 and 2 × 288 bytes.

For that pilot, the trace counted 106 direct wrapper calls, 26 nodes captured once and 35 graph launches. Production used 329 direct calls, 85 captured nodes and 34 graph launches. Nsight counted 1,028 and 3,283 actual kernel executions respectively, including work outside the DG launch wrapper. Captured nodes do not run until replay. The full-Courant network used 64 graph launches per run.

### Kernel selection

CUDA events bracketed 100 operations per graph, alternating order for seven timed rounds after warm-up. Values are median microseconds per operation on this card. The benchmark-only alternatives live in `experiments.cu` and are never compiled by the solver.

| Trial | Reference → candidate | Decision |
|---|---:|---|
| 64 irregular rows, nominal mean 128 | 15.26 → 3.05 | Warp reduction |
| 16,384 rows, nominal mean 16 | 10.96 → 9.01 | Keep CSR. Sliced packing took 8.97 ms, about 4,600 calls to recover |
| Full tier, 128 / 16,000 P2 cells | 3.51 → 3.74 / 125.25 → 113.05 | Element indexing for large groups only |
| Three compatible electric components, 1,500 P2 cells | 18.93 → 13.19 | Group the RK and AB material indices |
| Electric centered curl, 1,536 affine P2 cells | 31.75 → 35.93 | Retain tiled Maxwell |
| Electric backing midpoint, 1,536 affine P2 cells | 50.80 → 65.94 | Retain the separate swap and tiled correction |

The affine split and fused trials check one shear against the tiled kernel on interior and PEC faces, including untouched rows. Their results do not generalize to curved or impedance elements. The production mapped and impedance paths were kept. Independent port batching was not justified by the trace. Port lifts and network midpoint kernels together used about 2% of kernel time, and the measured network had one terminal. Replaying the schedule preserves the ordering of overlapping lifts. The host far-field check over 5 frequencies, 8,192 points and 181 directions took 493.55 ms with one thread and 128.84 ms with four, with byte-identical results.


## Correctness

For the supplied CPU versus CUDA regression, the metric is the maximum absolute difference divided by the peak magnitude of the CPU observable. Complex comparisons include phase.

| Observable | Standalone | Exterior source | Network |
|---|---:|---:|---:|
| Pilot scores | 5.81e-17 | | |
| DG receiver Ez | 4.79e-16 | 7.99e-16 | |
| Yee Ez | | 7.80e-16 | 7.68e-16 |
| Feed voltage | 3.30e-16 | | 4.05e-16 |
| Feed or network current | 3.11e-16 | | 7.56e-16 |
| Snapshot Ez | 3.39e-16 | | |
| Energy | 4.95e-16 | | |
| Complex far field | 2.99e-15 | 6.74e-15 | 7.42e-16 |
| Final E / H | 2.56e-16 / 4.61e-16 | | |

The pulse convergence fixture used mesh `932fa8cc9b290bb37867829bdd504a50f580073f64bc1be0e6ae81e6950bebaf`. CUDA and OpenMP completed exactly 1,905 of 2,783 samples for RK4, 7,464 of 10,964 for AB3 and 936 of 1,372 for LTS-AB3. These are counts, so the final zero-based indices are 1,904, 7,463 and 935. Pass streaks agreed exactly. Maximum peak-normalized errors over all three were 1.77e-16 for energy and 4.00e-16 for finite complex-DFT residuals. The short observed case ran all 36 samples.

For every timed pair, `compare_outputs.py` checked identical mesh hashes, integration clocks, sample counts, dataset paths, dtypes, shapes, marked centers, validity masks and nonfinite positions. The CSV uses a separate peak per dataset for these CUDA versus CUDA comparisons. A zero reference uses absolute error. The field control matched exactly. On the standalone sphere the final fields matched exactly, the largest relative change was 9.80e-13 in cross-polarized Eφ, and total RCS differed by 1.03e-14. Both coupled sphere configurations stayed within 2.08e-15. The refined sphere accepted the same mesh from 961 pilot elements. The separate replay tests compare forced direct and replayed fields, histories, traces, pole and wall states bit for bit. Other checks include mixed Yee precision, P1–P4, a coupled two-port study, active and excluded cells, a rejected pilot, two passes, simultaneous HDF5 and VTKHDF snapshots, DC and partial frequency batches, NaN/Inf, and wide offsets without allocating a huge recording.

The final DGTD CPU suite passed **594 tests** with 26 pandas deprecation warnings. The configuration and device-selection suites passed **144 tests** including mocked Metal selection. The full GPU command passed 91 tests and skipped 58 Metal tests. Five CUDA tests were added during that run. Rerunning the final collection in three disjoint groups on GPUs 1–3 gave **96 passed, 58 skipped** (36/42, 9/6 and 51/10 passed/skipped). There were no CUDA skips and no outstanding failures. Metal shaders and queue code were untouched. Apple hardware was unavailable, so Metal execution remains unverified.

The baseline GPU suite had 76 passes and 58 Metal skips. An initial baseline collection failed because the temporary copy lacked `testing.validation`. Restoring that fixture allowed the suite to run. The first implementation run had three CPU validation failures because the test containers lacked a CUDA attribute. Commit `37b7225d` fixed the host path. The 111 targeted tests and the complete CPU rerun passed. The first cold-cache timing launch also needed its empty cache directories created explicitly. All quoted cold times are from the clean rerun. The wheel built with `bdist_wheel` contained all 49 DGTD Python, header, CUDA and Metal source files byte for byte.

## Reproduction

- Linux, Intel Xeon Silver 4210 (two sockets), NVIDIA TITAN RTX 24,576 MiB, driver 595.45.04, NVCC 13.2.51, GCC 11.5.0, Nsight Systems 2025.6.3. Physical cards 1–3 initially showed 24,008, 24,019 and 24,019 MiB free, respectively. GPU 0 was busy with other work and was left alone. Card 1 ran the short comparisons, card 3 the sphere and radiation comparisons, and card 2 the full GPU suite. Each process saw its assigned GPU as device zero. CPU tests and runs on separate cards shared the host. Clocks were not locked.
- Python 3.13.12, PyCUDA 2026.1, NumPy 2.5.5, SciPy 1.18.1, Gmsh 4.15.2, Cython 3.3.2. The checkout used its existing virtual environment. Cython extensions were built in place with `python setup.py build_ext --inplace -j 6` using OpenMP and `-O3`. The timing environment set `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. The solver used its default Linux NVCC flags. The isolated kernel trials suppress NVCC warnings.
- Use a fresh checkout/output root for each revision. For the baseline use `c7566cf6` plus just the new `time_cuda.py` harness. It works with the original fixture definitions. Use the original transfers script on the baseline. The unsaved-surface option and kernel trials require the updated checkout. The additional radiation trial was run separately. Use distinct output directories even for warm-up. The per-card compiler cache was warm for the main table. Cold runs used separate empty PyCUDA and driver cache directories.
- The CUDA and OpenMP solver APIs require no new switches. Only the diagnostic script accepts `--no-save-surface` to exercise output without saved currents.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
A=testing/dgtd/acceleration_audit
OUT=$(mktemp -d)
python -m pytest tests/dgtd -m "not gpu" -q
python -m pytest tests/dgtd -m gpu --gpu-device=0 -q -rs
python -m pytest tests/config/test_simulation_config.py tests/config/test_model_config.py tests/test_device_id_resolution.py -q
python "$A/compare_backends.py" cuda
python "$A/trace_transfers.py"
python "$A/trace_transfers.py" --no-save-surface
python "$A/trace_cpu_exchange.py"
python "$A/far_field_threads.py"
python -m testing.dgtd.acceleration_audit.kernel_trials
python -m testing.dgtd.acceleration_audit.time_cuda "$OUT/audit" --cases observed field network host
python -m testing.dgtd.acceleration_audit.time_cuda "$OUT/cut" --cases radiation
nsys profile --cuda-memory-usage=true --cuda-graph-trace=node -t cuda --sample=none --cpuctxsw=none -o "$OUT/all" python -m testing.dgtd.acceleration_audit.time_cuda "$OUT/profile" --repeats 0
nsys stats --report cuda_gpu_kern_sum --format csv "$OUT/all.nsys-rep"
for i in 0 1 2 3
do
    python -m examples.dgtd.pec_sphere.run_dgtd --gpu 0 --order 2 --geometry-order 2 --integrator lts-ab3 --no-mesh-refinement --output "$OUT/standalone-$i"
    python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --gpu 0 --order 2 --geometry-order 2 --integrator lts-verlet --mesh-refinement --output "$OUT/refined-$i"
    python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --gpu 0 --order 2 --geometry-order 2 --integrator lts-verlet --no-mesh-refinement --output "$OUT/plain-$i"
done
python "$A/compare_outputs.py" "$BEFORE/standalone-1/dg_p2_coarse.h5" "$OUT/standalone-1/dg_p2_coarse.h5"
python setup.py bdist_wheel --dist-dir "$OUT/dist"
```

Set `BEFORE` to the baseline output root for the pairwise comparison. The Nsight SQLite tables used were `CUPTI_ACTIVITY_KIND_KERNEL`, `CUPTI_ACTIVITY_KIND_MEMCPY` and `CUDA_GPU_MEMORY_USAGE_EVENTS`. Group by CUDA context, sum kernel end minus start, measure the interval between successive kernels, and take the maximum running sum of device allocations minus frees. The solver destroys coupled contexts with some allocations still live. Each context starts its own memory accounting. Only the small CSV and report are tracked.
