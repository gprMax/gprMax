CST frequency-domain projects with standalone DGTD
==================================================

Use a saved **HF Frequency Domain** tetrahedral project to set up a
standalone DGTD simulation. The toolbox reads the parameters and supported
model history offline. gprMax builds its own tetrahedral mesh, advances
the fields in time and accumulates complex frequency-domain results by DFT.
It publishes a new CST project for visualisation. The normal workflow
requires no CST solver invocation. Only open trusted files in CST.

Quick start
-----------

Use the gprMax environment with standalone DGTD and Gmsh installed. Inspect
the evaluated model in SI units first. Supply unused output names.

.. code-block:: console

   python -m gprMax.toolboxes.cst guide.cst --inspect
   python -m gprMax.toolboxes.cst guide.cst --modes-only --output preview.cst
   python -m gprMax.toolboxes.cst guide.cst --output network.cst --gpu 0 --duration-ns 12 --energy-db -45

Omit ``--gpu`` for CPU execution. Open ``network.cst`` with its sibling
``network/Result`` directory. Keep ``network_dgtd/`` for the HDF5 solutions,
CSV data and stopping reports. A CST rebuild can discard external results.
The source file is unchanged. Use self-contained projects because external
sidecar assets and pre-existing results are excluded from the copy.

Networks and driven arrays
--------------------------

* The default sweep uses the saved frequency-domain excitation list.
  With all ports and modes selected, one independent transient per source
  channel gives all columns of the S-matrix. Two ports with two modes each
  require four solves and yield sixteen curves. Use ``--source 2 1`` for
  just the column driven by mode 1 of port 2. Mode and port numbers start
  at one. Each independent run has its own directory when several are needed.
* Matched waveguide ports use the **gprMax mode tracker**, including automatic
  intermediate solves, overlap matching and phase continuation. The saved
  mode reference frequency and optional ``--anchors-ghz`` values enter the
  basis. These anchors do not add measurement bins. A single equidistant
  interval spanning the band supplies the sweep count. Other grids default
  to 51 uniform points. Use ``--points`` to override it.
* **1D Results / S-Parameters** contains complex samples with valid
  power-wave normalisation. Invalid or evanescent samples are excluded.
  Check the validity columns in the raw CSV. Modal impedances are retained
  without conversion to a common 50 ohm reference. The triangular port-mode
  maps are under **2D/3D Results / Port Modes**.
* Repeat ``--drive PORT MODE AMPLITUDE PHASE_DEG DELAY_NS`` to solve a
  physical array coherently, including mutual coupling. The following
  example drives two elements in quadrature. **Active S-Parameters** shows
  the outgoing wave divided by the incident wave at each driven channel.
  These ratios depend on all drives.

.. code-block:: console

   python -m gprMax.toolboxes.cst array.cst --output quadrature.cst --drive 1 1 1 0 0 --drive 2 1 1 90 0

Saved frequency-domain ``CombineResults`` port combinations in the supported
history are solved separately after the independent sweep. Look for
``combination_1.cst`` and subsequent numbered projects in the run directory.
A saved ``FarfieldArray`` definition instead synthesises an uncoupled array
of identical elements. Rectangular progressions and explicit element lists
produce ``array_pattern.csv`` with complex polar fields. The native farfield
monitor contains the solved element so CST can apply its own array settings.

Discrete ports and loads
------------------------

Axis-aligned, zero-radius ``DiscretePort`` S-parameter terminals map to
matched transmission lines. Each line uses its own real reference impedance.
The adapter evaluates the voltage spectra at the exact sweep frequencies.
One ideal voltage port can drive a separate project. It produces the
valid input impedance bins from the DGTD voltage and current histories.
This is a DGTD extension. CST 2024 SP5 refuses to solve this source type
with its frequency-domain solver. Use a discrete S-parameter port for a
paired FEM comparison.
Series and parallel RLC loads use scalar rational admittances, with pure
resistors implemented as unexcited resistive sources. Use SI component
values. Repeated series poles, active loads and overlapping constraints
are unsupported.

**Line feeds are experimental.** A zero-width current path can give a
strongly mesh-dependent input impedance. The two-point PEC dipole test
showed a large discrepancy with CST even after the transient settled.
For a known physical gap, ``--feed-width-mm 1 4`` explicitly replaces the
line at port 1 with a 4 mm square vacuum prism extending between the
endpoints. Use this only when it represents the intended feed. It changes
the model. The copied CST geometry retains the original port. Compare
like feed geometries and check the resulting impedance under refinement.

Fields, radiation and radar cross section
-----------------------------------------

Add frequency-domain E-field, H-field or farfield monitors to the saved
CST model. Each monitor uses its saved frequency. Omitting near-field
monitors avoids the volume DFT allocation.

* **Mesh View** displays the physical DGTD mesh including the PML. Auxiliary
  port guides are excluded. If independent refinements give different
  meshes, open each channel's ``fields.cst`` for its volume fields.
* **2D/3D Results / E-Field** and **H-Field** use element-local complex
  spectra from ``/volume_dft/volume1/tetrahedra``. The DFT uses the negative
  exponential and includes the time step. Units are V s/m and A s/m.
  CST displays four corners and six edge midpoints per element. P1 and
  P2 are preserved and higher orders are sampled. Adjacent tetrahedra can
  have distinct tangential traces. The HDF5 records preserve both.
* **Farfields** uses the upwind numerical flux on a fitted Huygens box.
  Both traces lie outside the absorber. The exporter deposits equivalent
  currents on CST's integration grid. For antennas it normalises to 1 W
  radiated for **Directivity**. Gain and efficiency are unavailable.
* Use a full, port-free model with a stored linear plane wave for scattering.
  The propagation normal and electric vector must be perpendicular.
  **Radar Cross Section** contains total, co-polar and cross-polar curves
  in square metres. The 3D monitor uses the incident electric spectrum.
  ``--angular-step 5`` samples every five degrees. The spacing must divide
  180 degrees. Check the incident-spectrum validity in the raw results.

DGTD time and mesh controls
---------------------------

.. code-block:: python

   from gprMax.toolboxes.cst import read_project, build_scene, run_project

   model = read_project("guide.cst")
   scene = build_scene(model, source=(1, 1), order=2, duration=12e-9)
   run_project("guide.cst", "refined.cst", refinements=2,
               compare_refinements=True, pml=0.006, max_size=0.00235,
               duration=12e-9, energy_db=-45, dft_tolerance=1e-3,
               consecutive=3, points=51)
   run_project("array.cst", "phased.cst",
               drives={(1, 1): (1, 0, 0), (2, 1): (1, 90, 0)})

Python lengths and times are metres and seconds. Drive tuples give
amplitude, phase in degrees and delay in seconds. Use ``feed_widths={1: 0.004}``
for the optional square feed. ``build_scene`` prepares one transient and
``run_project`` orchestrates the sweep and publication.

The default is P2 on a coarse linear tetrahedral mesh with 20 mm UPML.
Use ``--order``, ``--max-size-mm`` and ``--pml-mm`` to study spatial error.
For curved boundaries, ``--curvature-points`` sets the target number of
mesh edges per circle while keeping the viewer geometry linear.
``--refinements 1`` or ``2`` allows local adaptation pilots. A proposal
can be rejected on cost or quality grounds. ``--compare-refinements``
repeats the accepted coarser levels for isolated port runs and records
changes at common valid frequencies in ``mesh_comparison.json``.

The default upper time limit uses twenty estimated pulse widths.
``--duration-ns`` overrides it. The default stopping test requires
residual energy below -40 dB and relative complex DFT change below 0.001
for three consecutive checks after excitation. Controls are ``--energy-db``,
``--dft-tolerance`` and ``--consecutive``. Use ``--no-convergence`` or
``energy_db=None`` for the full window. The saved CST transient controls
have no effect. Inspect ``convergence.json`` for each run. ``time_window``
means the stopping test remained unsatisfied. Near-zero channels can give
large relative changes. Check the absolute change in the quantity of interest
across time windows as well as meshes.

Import scope and validation
---------------------------

The reader handles declarative saved history with parameter arithmetic,
bricks, straight picked Z-face extrusions, smooth solid cylinders and
spheres, material changes and renames, PEC, isotropic materials with
constant conductivities and smooth nonmagnetic lossy metals. It requires
vacuum background and expanded open boundaries. Waveguide ports need free
coordinates and zero reference-plane offset. Use full models for line
terminals, scattering and round solids crossing a symmetry plane.

The reader does not execute VBA. General CAD operations, time-domain or
hexahedral solver projects, mixed modal and discrete networks, arbitrary
subvolume monitors, explicit loss tangent and dispersive fits, and arbitrary
solver settings are outside this importer. Review ``--inspect`` before a run.
The native result layout is experimental and version-specific.

Checks with CST Studio Suite 2024 SP5 used second-order tetrahedral FEM.
The largest absolute complex difference over five frequencies was 0.00116
for a P2 straight WR90 guide and 0.0131 for a P1 two-mode guide. Both hit
their DGTD time limits. The native CST reader reproduced all 100 exported
complex samples exactly. The radiating two-element P2 example had a larger
active-reflection difference of 0.0717. These are individual checks of
import, numerical agreement and readback. Establish convergence for each
new model before using the results for design.

Comparing with a CST reference
------------------------------

Save the independent CST tetrahedral FEM solution with its result directory.
Check that the reference planes, mode ordering, mode phases, impedances,
frequency units and sampling points agree. Close both projects. From the
repository root, with the CST Python libraries available, run

.. code-block:: console

   python testing/other_codes/cst/dgtd/compare_networks.py guide.cst network.cst errors.csv

The comparison writes the complex difference magnitude for each common
sample and reports missing samples on both sides. Supply ``--limit`` with
an absolute tolerance to require full coverage and enforce a threshold.
The output file must be new. Repeat at higher CST mesh resolution and with
longer DGTD time windows before drawing a conclusion about a discrepancy.
