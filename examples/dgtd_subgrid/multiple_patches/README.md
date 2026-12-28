# Track a pulse through two separate DGTD inserts

The [model](dgtd_patches.py) puts two 20 mm square inserts in a 5 mm
FDTD grid. Both contain free space. With material reflections removed,
you can follow the same 3 GHz pulse through the two meshes.

From the directory containing `examples/`, run with gprMax and Gmsh
available.

```bash
python -m examples.dgtd_subgrid.multiple_patches.dgtd_patches
```

Open `two_patches.h5`. Each receiver records 1.5 ns, long enough to
follow the pulse through both inserts and past the receiver on the Yee
grid. The insert IDs give each local receiver a distinct path even
though both were declared with the name `middle`.

| Electric-field trace | Receiver x | Approximate absolute peak time |
| --- | ---: | ---: |
| `dgtd/near/rxs/rx1/Ez` | 60 mm | 0.55 ns |
| `dgtd/far/rxs/rx1/Ez` | 160 mm | 0.90 ns |
| `rxs/rx1/Ez` | 210 mm | 1.06 ns |

The two insert centers are 100 mm apart. At the speed of light in
free space that adds about 0.33 ns, close to the observed delay.
For each dataset, multiply the zero-based peak index by its
`SampleInterval` and add `TimeSampleOffset`. Both attributes are in seconds.

## Share a refinement pilot

Run the same model with local mesh refinement enabled on both inserts.

```bash
python -m examples.dgtd_subgrid.multiple_patches.dgtd_patches --refine
```

In `two_patches_refined.h5`, inspect `dgtd/near/mesh_refinement/pass_1` and
`dgtd/far/mesh_refinement/pass_1`. The two patches sample a single pilot
run and each accepts or rejects its own mesh. Check `samples`, `accepted`
and `candidate_triangles` in each group. In this run both patches used
77 pilot samples. The near patch accepted 104 triangles and the far
patch accepted 102. Both kept the peak times shown above.

During the production run, `2 * substeps_per_half_step * integration_dt`
equals `host_dt` for each patch. The local step counts can differ.

Omit both patch IDs to use `dgtd/dgtd` and `dgtd/dgtd2` in declaration
order. Explicit names keep the trace paths stable if you reorder the inserts.
