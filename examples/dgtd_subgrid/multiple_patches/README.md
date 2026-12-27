# Track a pulse through two separate DGTD inserts

The [model](dgtd_patches.py) puts two 20 mm square inserts in a 5 mm
FDTD grid. Both contain free space. With material reflections removed,
you can follow the same 3 GHz pulse through the two meshes.

From the directory containing `examples/`, run with gprMax and Gmsh
available.

```bash
python -m examples.dgtd_subgrid.multiple_patches.dgtd_patches
```

Open `two_patches.h5`. The insert IDs give each local receiver a distinct
path even though both were declared with the name `middle`.

| Electric-field trace | Receiver x | Approximate absolute peak time |
| --- | ---: | ---: |
| `dgtd/near/rxs/rx1/Ez` | 60 mm | 0.55 ns |
| `dgtd/far/rxs/rx1/Ez` | 160 mm | 0.90 ns |
| `rxs/rx1/Ez` | 210 mm | 1.06 ns |

The two insert centers are 100 mm apart. At the speed of light in
free space that adds about 0.33 ns, close to the observed delay.
For each dataset, multiply the zero-based peak index by its
`SampleInterval` and add `TimeSampleOffset`. Both attributes are in seconds.
