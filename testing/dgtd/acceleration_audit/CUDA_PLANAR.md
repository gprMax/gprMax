# Planar CUDA transfers and source launches

The [probe](trace_planar.py) runs the same five models on the original
`DGTD_subgrid` solver at `19b27922` and the updated solver. Both runs used
a TITAN RTX. The slab uses single precision and the other models use
double precision. Both FDTD runs use automatic tracking, automatic anchors
and the default CPU aperture solver.

| Model | Counted operation | Before | After |
| --- | --- | ---: | ---: |
| 64 Yee steps, TE subgrid with a driven port and line source | Full source uploads of 18,720 bytes | 8,064 | 0 |
| Same TE subgrid | Field downloads of 18,720 bytes for the modal spectrum | 64 | 0 |
| 64 Yee steps, TM subgrid with a plane wave and line source | Full source uploads of 20,736 bytes | 4,992 | 0 |
| Buried cylinder, P1 pilot | Bytes read to score the mesh | 58,589,280 | 2,960 |
| Matched dielectric slab, 2,121 steps and 40 anchors | Modal source launches | 330,876 | 4,240 |
| Matched copper guide, 1,200 steps and 16 anchors | Modal source launches | 76,800 | 2,400 |
| Same copper guide, 14 convergence checks | Bytes read during checkpoint synchronization | 11,164,864 | 58,160 |

The TE subgrid returns one 1,728-byte spectrum at output. The cylinder
returns one score per pilot triangle and still writes the final production
fields. Most of the remaining copper checkpoint traffic comes from new
receiver samples. The counts cover direct PyCUDA array calls from DGTD
modules, reads inside `sync_for_check` and electric and magnetic source
launches. They exclude driver transfers and other kernels. Use a profiler
or a wall clock to measure the speed of a complete simulation.

The cylinder's final fields and first receiver trace agreed exactly.
The first subgrid receiver traces on the Yee host changed by less than
1.1 × 10⁻¹⁵ in relative L2 norm. The maximum absolute difference between
complex scattering coefficients, over the same frequency and mode pairs,
was 7.32 × 10⁻¹⁴ for the driven DGTD port, 2.55 × 10⁻⁷ for the dielectric
slab and 4.44 × 10⁻¹⁶ for the copper guide.

## Reproduce

Keep a copy of `trace_planar.py` outside both checkouts. In the root of
each checkout, use its compiled extensions, Gmsh, PyCUDA and test
dependencies. Set `PROBE` to the path of the copy and `RESULTS` to a
fresh directory for each revision. Choose an available device.

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD" python "$PROBE" "$RESULTS"
```

Compare the complex columns of `port_dgtd_active_sparameters.csv`,
`slab_sparameters.csv` and `copper_sparameters.csv`. Check
`dgtd/final_fields` in `cylinder.h5`, and `rxs/rx1/Hz` and `rxs/rx1/Ez`
in `port.h5` and `plane.h5`, respectively.
