# Impedance surfaces and eigenmode ports

Use this map when changing an input, an output or an example. Each row
links to the source files that describe the same behaviour.

| Topic | Practical guide | Theory | Examples |
| --- | --- | --- | --- |
| Impedance surfaces | [Material choice, geometry and fitting](source/impedance_surfaces.rst) | [Surface updates and stability](source/impedance_surfaces_theory.rst) | [Surface examples](../examples/features/impedance_surface/) |
| Yee eigenmode ports | [Placement, excitation and termination](source/eigenmode_port.rst) | [Mode solver and wave decomposition](source/eigenmode_port_theory.rst) | [Port examples](../examples/features/eigenmode_ports/) |
| Tracking modes across frequency | [Tracking controls and diagnostics](source/eigenmode_tracking.rst) | [Mode assignment and residuals](source/eigenmode_tracking_theory.rst) | [Port examples](../examples/features/eigenmode_ports/) |
| DGTD eigenmode ports | [Apertures, modes and matching](source/DGTD_eigenmode.rst) | [DGTD theory](source/DGTD_theory.rst) | [DGTD examples](source/DGTD_examples.rst) |

Compare the [Python API](source/input_api.rst) and [hash commands](source/input_hash_cmds.rst)
when a setting changes. Check the [solver map](source/_includes/solver_api.csv)
for placement restrictions. The [shared port output summary](source/_includes/eigenmode_port_outputs.rstinc)
appears in both input references. The [output guide](source/output.rst)
defines the HDF5 datasets and CSV files.

Run the examples from a source checkout. The [guide tests](../tests/test_guide_examples.py)
compare the first programs with their downloads and exercise the migration examples.
The [API tests](../tests/test_api_keyword_validation.py) compare the solver map
with the exported Python objects.
