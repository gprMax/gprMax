# Regression checks — 12 September 2026

Windows CPU validation used the existing `gprMax2` Python environment with
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MPLBACKEND=Agg`.
Temporary pytest files were placed in an unused directory inside `.pytest_cache`.

The broad run completed with **1,543 passed, 12 skipped, 16 deselected, and two
accelerator environment failures** in 715 seconds. All selected CPU checks passed.
The exact selection was:

```text
python -m pytest tests/impedance_surfaces tests/pml tests/eigenmode/ports/test_virtual_waveguide_impedance.py tests/eigenmode/ports/test_virtual_waveguide_coupling.py tests/eigenmode/ports/test_virtual_waveguide_integration.py tests/cmds_multiuse/test_virtual_waveguide_commands.py tests/cmds_multiuse/test_eigenmode_source_2d.py tests/fdfd_eigenmode_solver --ignore=tests/pml/test_opencl_pml_geometry_fixed.py --ignore=tests/pml/test_opencl_pml_range_solve.py --ignore=tests/fdfd_eigenmode_solver/test_virtual_waveguide_device.py -k "not device" -q --basetemp=.pytest_cache/sibc-regression
```

- The 12 skips require MPI and parallel HDF5, unavailable in this environment.
- `test_cuda_multimode_virtual_waveguide_matches_cpu` failed during CUDA
  preprocessing. A minimal compiler probe confirmed `nvcc fatal: Cannot find
  compiler 'cl.exe' in PATH`; the CUDA toolkit itself is installed.
- `test_opencl_multimode_virtual_waveguide_matches_cpu` failed because the sandbox
  denies creation of the pytools cache under the user's `AppData/Local` directory.
  It did not reach the field comparison.

These two accelerator tests were included because their names do not contain
`device`. To repeat only the selected CPU scope, additionally exclude them with
`-k "not device and not cuda_multimode and not opencl_multimode"`. Accelerator
results here describe the CPU implementation available in September.

After the final source-storage optimization and additional PEC-only 2D tests,
the focused selection below passed **211 tests** in 145 seconds. These overlap
the broad run and are not an additional count of unique regressions.

```text
python -m pytest tests/impedance_surfaces/test_2d_sibc.py tests/impedance_surfaces/test_legacy_pmc_warning.py tests/pml/test_profile_guard.py -q --basetemp=.pytest_cache/sibc-focused
```

A subsequent seven-test selection also passed after strengthening assertions for
independent Foster state storage, resetting all four PML histories and both SIBC
history arrays, and suppressing the legacy warning at PMC symmetry planes:

```text
python -m pytest tests/impedance_surfaces/test_2d_sibc.py tests/impedance_surfaces/test_legacy_pmc_warning.py -k "virtual_continuation or symmetry_planes" -q --basetemp=.pytest_cache/sibc-reset
```

Both guide examples ran for their default 1,200 steps. These commands
used the single matched port available in the archived model.

```text
python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TM --wall pmc
python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TE --wall foster
```

The separate analytical instability reproduction also passed:

```text
python -m testing.validation.impedance_surface.investigate_pml_profile --analytic-only
```

It retains the continuous/discrete unstable-symbol calculation independently of
normal model construction. No public bypass of the new PML error is provided.

The [physics report](README.md) records the 288 physical/virtual comparisons,
36 matched-timestep 3D comparisons, and twelve 20,000-step runs. The
[PMC report](../../../sibc_based_pmc/2d_validation.md) adds exact discrete-mode checks.
`git diff --check` passed. A full Sphinx documentation build was not run because
Sphinx is not installed in this environment; the executable examples were tested.

## Commit preparation

After applying the repository's Black/isort settings, **270 tests passed** in
212 seconds with this selection:

```text
python -m pytest tests/impedance_surfaces/test_2d_sibc.py tests/impedance_surfaces/test_automatic_timestep.py tests/impedance_surfaces/test_pmc_api.py tests/impedance_surfaces/test_legacy_pmc_warning.py tests/pml/test_profile_guard.py tests/eigenmode/ports/test_virtual_waveguide_impedance.py tests/fdfd_eigenmode_solver/test_fdfd_1d_mode_solver.py -q
```

All applicable staged pre-commit hooks passed: whitespace, end-of-file,
added-file size, Black, and isort. YAML/TOML checks had no staged inputs.
The repository-wide hook audit was run in a temporary review copy: it found
pre-existing formatting issues outside this change and was stopped during the
remaining repository-wide Black pass. Only this commit's files received fixes;
a clean repository-wide formatting result is not claimed.

## Matched port example rerun

**Archived single-port results.** The table records the earlier 22 GHz
continuous-wave model. The [current example](../../../../../examples/features/impedance_surface/matched_port_2d/README.rst)
launches an 18–26 GHz pulse between two matched ports at the ends of
finite impedance walls. Its reflection and transmission have a separate
broadband reference.

The archived `matched_port_2d.py` example used `EigenmodePort(matched=True)`.
Each case ran for 1,200 steps in double precision on CPU and CUDA (TITAN RTX).
The port used the default 30-cell extension, 12-cell PML and six-cell source
clearance. The older example explicitly chose 24, eight and four cells,
respectively. Changing to the defaults changed the measured reflection by
at most 0.0174 dB across these six cases.

The table gives `20 log10 |S11|` at the 22 GHz drive frequency, in dB.

| Polarisation | Wall | CPU | CUDA |
| --- | --- | ---: | ---: |
| TM | PMC | −74.25493 | −74.25493 |
| TM | Resistive | −69.82270 | −69.82270 |
| TM | Foster | −69.65543 | −69.65543 |
| TE | PMC | −68.54496 | −68.54496 |
| TE | Resistive | −74.23735 | −74.23735 |
| TE | Foster | −74.23993 | −74.23993 |

The maximum absolute difference in complex `S11` was 1.32 × 10⁻¹⁵ or less.
For each run the largest absolute receiver-sample difference divided by
the largest absolute CPU receiver sample was at most 4.08 × 10⁻¹⁵. These
measurements compare implementations of the same discretisation. They do
not estimate the error relative to a continuum waveguide.

For the archived example, run `--mode TM` and `--mode TE` with `--wall pmc`, `--wall resistive`
and `--wall foster`. Add `--gpu 0` for CUDA and choose distinct
`--output-dir` paths. The complex coefficient is in
`eigenmode_ports/port1/S` and the receiver samples are in `rxs/rx1`.
