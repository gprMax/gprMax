# Track a pulse through two DGTD subgrids

The [model](dgtd_subgrids.py) puts two 20 mm square subgrids in a 5 mm
FDTD grid. Both contain free space. With material reflections removed,
you can follow the same 3 GHz pulse through the two meshes.

From the directory containing `examples/`, run with gprMax and Gmsh
available.

```bash
python -m examples.dgtd_subgrid.multiple_subgrids.dgtd_subgrids
```

Open `two_subgrids.h5`. Each receiver records 1.5 ns, long enough to
follow the pulse through both subgrids and past the receiver on the Yee
grid. The subgrid IDs give each local receiver a distinct path even
though both were declared with the name `middle`.

| Electric-field trace | Receiver x | Approximate absolute peak time |
| --- | ---: | ---: |
| `dgtd/near/rxs/rx1/Ez` | 60 mm | 0.55 ns |
| `dgtd/far/rxs/rx1/Ez` | 160 mm | 0.90 ns |
| `rxs/rx1/Ez` | 210 mm | 1.06 ns |

The two subgrid centers are 100 mm apart. At the speed of light in
free space that adds about 0.33 ns, close to the observed delay.
For each dataset, multiply the zero-based peak index by its
`SampleInterval` and add `TimeSampleOffset`. Both attributes are in seconds.

## Share a refinement pilot

Run the same model with local mesh refinement enabled on both subgrids.

```bash
python -m examples.dgtd_subgrid.multiple_subgrids.dgtd_subgrids --refine
```

In `two_subgrids_refined.h5`, inspect `dgtd/near/mesh_refinement/pass_1` and
`dgtd/far/mesh_refinement/pass_1`. The two subgrids share a pilot run
and each accepts or rejects its own mesh. Check `samples`, `accepted`
and `candidate_triangles` in each group. In this run both subgrids used
77 pilot samples. The near subgrid accepted 104 triangles and the far
subgrid accepted 102. Both kept the peak times shown above.

During the production run, `2 * substeps_per_half_step * integration_dt`
equals `host_dt` for each subgrid. The local step counts can differ.

Omit both subgrid IDs to use `dgtd/dgtd` and `dgtd/dgtd2` in declaration
order. Explicit names keep the trace paths stable if you reorder the subgrids.
