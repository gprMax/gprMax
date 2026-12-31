.. _cst-toolbox:

CST frequency-domain projects with standalone DGTD
==================================================

Use this toolbox to run a saved **CST HF Frequency Domain** tetrahedral
model in gprMax and view the results in CST. The toolbox reads the supported
model history and parameter values offline. gprMax builds a new tetrahedral
mesh, launches broadband transients and takes discrete Fourier transforms
(DFTs). It writes a separate CST project, leaving the input untouched.

You need a working :doc:`standalone DGTD installation <DGTD>` with Gmsh.
Reading, solving and exporting require no CST solver or Python libraries.
Creating a reference project, solving it in CST or inspecting the native
results with CST requires a suitable CST installation. The native result
format is experimental. The examples were checked with CST Studio Suite
2024 SP5. See :doc:`CST_validation` for numerical results and open issues.

.. contents:: On this page
   :local:
   :depth: 1

Run a two-port waveguide
------------------------

Start with a self-contained project. In CST choose **HF Frequency Domain**
and **Tetrahedral**, set a positive frequency range, and save the model
after rebuilding it. For the first run use a vacuum background, expanded
open boundaries, two matched waveguide ports and one mode per port. Select
all ports in the frequency-domain excitation list. Save any field or
farfield monitors you want before exporting the model.

If you do not have a project, download the :download:`WR90 history
<../../testing/other_codes/cst/dgtd/wr90.txt>`. It defines a 24 mm straight
guide with a 22.86 mm by 10.16 mm bore and five frequencies from 8 to 11 GHz.
The following optional step uses CST's Python environment on Linux. Review
the history first. Run it in a new folder containing ``wr90.txt``.

.. code-block:: python

   from pathlib import Path
   import cst.interface

   target = Path("guide.cst").resolve()
   if target.exists() or target.with_suffix("").exists():
       raise FileExistsError(target)
   env = cst.interface.DesignEnvironment.new(gui_linux=False)
   try:
       project = env.new_mws()
       try:
           project.model3d.add_to_history("WR90", Path("wr90.txt").read_text())
           project.save(str(target))
       finally:
           project.close()
   finally:
       env.close()

In the **gprMax environment** start with an inspection and a mode preview.

.. code-block:: console

   python -m gprMax.toolboxes.cst guide.cst --inspect
   python -m gprMax.toolboxes.cst guide.cst --output preview.cst --modes-only --pml-mm 6

1. Check ``band``, ``ports``, ``solids``, ``symmetry`` and ``monitors`` in
   the JSON output. Evaluated positions are in metres and frequencies in
   hertz. Raw parameters and array history retain CST units. Inspection
   reads the saved history. It does not mesh the model or validate every
   option used at solve time.
2. Open ``preview.cst`` in CST. Inspect the mode orientation and profile
   under **2D/3D Results / Port Modes**. Preview requires waveguide ports.
   Refinement needs a transient solve.
3. Use another unused output name to compute the full network. This command
   requests the 7 ns run from :doc:`CST_validation`. Add ``--gpu 0`` to use
   CUDA device 0. The default is CPU.

.. code-block:: console

   python -m gprMax.toolboxes.cst guide.cst --output network.cst --pml-mm 6 --duration-ns 7 --points 5

Open ``network.cst`` and expand **1D Results / S-Parameters**. Expect four
complex curves for the two-port example. Check both through paths and both
reflections. Close the project before reading it with another application.

* Keep ``network.cst`` beside ``network/Result/``. The project uses these
  external results. Rebuilding it in CST can discard them. Only open
  projects you trust. The copy excludes pre-existing sidecar results and
  external assets.
* Keep ``network_dgtd/`` for reproducibility. Each independent excitation
  has a subdirectory such as ``port1_mode1/`` when the sweep has multiple
  sources. A single solve uses the run directory directly.
* Check ``convergence.json``, ``simulation.h5`` and
  ``simulation_sparameters.csv`` in each channel directory. Modal runs
  also produce ``cst.modes.h5``. Missing frequencies in CST can be
  diagnosed from the raw power and coefficient validity flags.

What the importer accepts
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 19 40 41
   :class: api-parameters

   * - Feature
     - Supported subset
     - Limits
   * - Project
     - Self-contained 3D microwave model with saved parameters and
       declarative history. Arithmetic expressions can use parameter
       names, powers and square roots.
     - No time-domain or hexahedral solver models, 2D scenes, FDTD
       subgrids, live parameter sweeps or execution of VBA. Save a separate
       evaluated project for each design.
   * - Solids
     - Bricks, straight picked Z-face extrusions, smooth solid spheres and
       axis-aligned circular cylinders. Supported changes include renaming a
       solid and changing its material.
     - No general CAD import, Boolean history, tapered or twisted extrusions,
       zero-thickness bricks, hollow or faceted round solids.
   * - Materials
     - Vacuum, PEC, constant isotropic relative permittivity, permeability
       and electric or magnetic conductivity. Smooth nonmagnetic lossy
       metals use a surface impedance fit over the project band.
     - No anisotropic or dispersive CST fits, explicit loss tangent or
       metal roughness in this adapter.
   * - Exterior
     - Vacuum with six expanded open faces. The automatic clearance uses the
       wavelength at band centre divided by the saved distance factor
       (default four). Equal background spaces on all six faces can increase
       that clearance. DGTD adds its own UPML.
     - No unequal spaces, positive spaces below the automatic clearance,
       periodic boundaries or Floquet
       ports. Centred electric and magnetic symmetry planes are limited to
       modal problems. Use a full model for round solids crossing a plane.
   * - Ports
     - Matched waveguide ports in free coordinates, discrete edge or
       rectangular face S-parameter ports, or a single ideal voltage
       excitation. Linear passive RLC loads can accompany a supported model.
     - No mixed modal and discrete S-matrix, reference-plane offset, custom
       polarisation adjustment, current port, arbitrary circuit or automatic
       de-embedding. See :ref:`cst-volume-feeds` for the face geometry
       requirements and the finite-volume approximation.
   * - Monitors
     - In-band **frequency** monitors for E, H and farfield. Use a stored
       linear plane wave for scattering.
     - No CST time monitors, arbitrary monitor subvolumes, gain or efficiency
       export. The history reader only implements selected solver options.

Use the project's evaluated dimensions and inspect the resulting mesh.
A readable file alone does not establish that every CST setting has been
reproduced. Save unsupported CAD as a simplified project or build the
model with :doc:`the gprMax API <DGTD_API_reference>`.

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

Download the :download:`two-mode guide <../../testing/other_codes/cst/dgtd/two_modes.txt>`
or :download:`two-aperture array <../../testing/other_codes/cst/dgtd/array.txt>`
history to try these workflows. Create the corresponding ``.cst`` file in
the same way as the WR90 example.

Saved frequency-domain ``CombineResults`` port combinations in the supported
history are solved separately after the independent sweep. Look for
``combination_1.cst`` and subsequent numbered projects in the run directory.
A saved ``FarfieldArray`` definition instead synthesises an uncoupled array
of identical elements. Rectangular progressions and explicit element lists
produce ``array_pattern.csv`` with complex polar fields. The native farfield
monitor contains the solved element so CST can apply its own array settings.

.. _cst-volume-feeds:

Discrete ports and lumped loads
-------------------------------

The two endpoints of a zero-radius CST discrete edge port or lumped element
specify its length, axis and reference direction. They must be distinct,
explicitly positioned and aligned with x, y or z. DGTD centres a tagged
vacuum volume on each segment. The end faces pass through the endpoints.
The copied CST history retains the original terminals.

**CST edge and face ports.** In CST Studio Suite 2024 SP5, choosing
two points defines a discrete **edge** port. Its wire follows mesh edges.
The radius setting is a virtual correction and the wire remains infinitely
thin in the mesh. The tetrahedral frequency-domain solver also supports
a discrete **face** port. Use the following procedure for a rectangular sheet.

#. Pick an edge on each of the two opposing conductor faces in
   **Pick Edge Mode**. The two edges define the boundaries of the sheet.
#. Choose **Simulation → Sources and Loads → Discrete Port**. Select a
   linear face for parallel straight edges.
#. Select **S-Parameter**, enter the reference impedance, and check the
   direction arrow. The tetrahedral frequency-domain solver excites and
   monitors the whole sheet.

For example, the :download:`CST face-port history
<../../testing/other_codes/cst/dgtd/dipole_face.txt>` picks two 1.77123 mm
edges centred at :math:`z=\pm2` mm. The :download:`edge-port history
<../../testing/other_codes/cst/dgtd/dipole.txt>` has the same dipole and
terminal centres. See the :ref:`dipole comparison <cst-dipole-comparison>`
for the sensitivity to feed geometry and exterior clearance.

**Importing a face.** The history must give two equal, parallel,
axis-aligned edges as explicit ``Pick.AddEdge`` coordinates. The
``DiscreteFacePort`` must be a full-size linear S-parameter port.
Its two reference points must be the edge centres and the segment
joining them must lie along another coordinate axis. Curved or
projected faces and picks that require CAD topology lookup are
unsupported. Check the saved history if the GUI uses a different
selection command.

DGTD keeps the picked width, the terminal separation and the current
direction. It extrudes the sheet equally on both sides along its
normal. The default total thickness is one quarter of the smaller
of the picked width and the automatic square width defined below.
A narrower rectangular PEC contact can further limit that thickness.
For the example the current flows along z and the width lies along x.
The feed extends 0.2214 mm on either side of the sheet along y.

.. code-block:: console

   python -m gprMax.toolboxes.cst dipoleFace.cst --inspect
   python -m gprMax.toolboxes.cst dipoleFace.cst --output face.cst --face-thickness-mm 1 0.4

In Python use ``face_thicknesses={1: 0.0004}`` for the same 0.4 mm
total thickness. A face fixes the width, so the edge-port width and
radius switches do not apply. The report records ``face_axis`` for the
picked width, ``normal_axis`` for the extrusion, ``axis`` for the
current and ``thickness`` in metres.

Thickness is a modelling choice. CST calculates the field over a sheet.
DGTD distributes the terminal current throughout a rectangular volume.
Changing its thickness can change the reactance. Check sensitivity to
thickness at fixed width and repeat the mesh study at fixed dimensions.
For a physical connector, model its conductors and dielectric explicitly
and excite a waveguide port on a suitable cross section.

**Automatic square feeds for edge ports and loads.** No sizing options are required. The toolbox
uses the upper edge :math:`f_{\max}` of the saved band to calculate the
initial side length of each square cross section,

.. math::

   w_0 = \sqrt{\pi}\,\frac{c_0}{100 f_{\max}}.

This gives the same area as a circle of radius :math:`c_0/(100 f_{\max})`
in vacuum. Linear tetrahedra represent the flat sides exactly. For a
2–3 GHz project the initial width is 1.77123 mm and the area is 3.13725 mm².
The toolbox reduces automatic widths to fit the geometry.

* For an endpoint on a rectangular PEC brick face, the width is limited
  to twice the distance from the endpoint to the nearest edge of the face.
* For parallel terminals that overlap along their axis, let :math:`d`
  be the larger of their two transverse coordinate separations. Two
  automatic squares are each limited to width :math:`d`. For example, a
  port and shunt 1 mm apart along x have 1 mm square cross sections that
  share a side. If one terminal has an explicit width or diameter
  :math:`D`, the other is limited to :math:`2d-D`.

The resulting width stays fixed across DFT bins, excitation columns and
mesh refinement. Changing the upper band edge can change the estimate.
The cross section affects input impedance. Use measured dimensions when
available and specify a fixed size when comparing different bands.

.. code-block:: console

   python -m gprMax.toolboxes.cst dipole.cst --inspect
   python -m gprMax.toolboxes.cst dipole.cst --output automatic.cst
   python -m gprMax.toolboxes.cst dipole.cst --output round.cst --feed-radius-mm 1 1.5
   python -m gprMax.toolboxes.cst dipole.cst --output square.cst --feed-width-mm 1 2.65
   python -m gprMax.toolboxes.cst shunt.cst --output loaded.cst --feed-width-mm 1 0.8 --load-width-mm 1 0.8

Repeat a switch for each port or load that needs an override. Width
means the side of a square block. Radius means the distance to the
cylinder rim. Use only one shape per terminal. Port numbers are CST
numbers. Lumped elements are numbered from one in history order.
Use ``--load-radius-mm 1 0.4`` for a round first load with a 0.4 mm radius.

Check ``volume_feeds`` in the inspection output or ``volume_feeds.json``
in each run folder. For an automatic square, ``initial_width_m`` gives
the estimate, ``width`` gives the actual side length in metres and
``limited_by`` identifies any restriction. For round feeds ``radius``
is in metres. The ``nominal_area_m2`` and ``mesh_area_m2`` values agree for
square feeds. Round feeds use an inscribed polygon. Start and end
coordinates follow the CST direction. Axis indices 0, 1 and 2 mean x, y
and z.

Use a full model with no symmetry. Check that the entire cross section
fits the contact faces, especially for round conductors and explicit
dimensions. The importer preserves explicit dimensions and rejects
overlapping feed interiors or intersections with non-vacuum solids.
It checks bounding boxes, which can reject close round objects.
It cannot verify electrical contact.

Read :ref:`dgtd-feed-physics` for the field and current equations and
:ref:`cst-feed-study` for the measured sensitivity to shape and area.
For a square with the same nominal area as a circle, use width
:math:`\sqrt{\pi}a`. For the exact area of the polygonal mesh use
:math:`\sqrt{A_n}` from the comparison. Hold that width fixed during
refinement. See :doc:`DGTD_feed_resolution` for the time-step limits
and the role of the first layer of elements around a feed.

Use :download:`the dipole history <../../testing/other_codes/cst/dgtd/dipole.txt>`
to reproduce the first four commands. The shunt command requires a
separate model with one lumped element.

* A discrete S-parameter port connects to a matched DGTD transmission line
  with its own positive real reference impedance. The adapter transforms
  voltage traces at the requested frequencies and preserves the directed
  reference when the endpoints are reversed.
* One ideal voltage source produces valid in-band input impedance bins.
  This is a DGTD extension. CST 2024 SP5 rejected this excitation for
  its frequency-domain solver. No S-matrix is reported for this case.
* Passive series and parallel RLC loads use scalar rational admittances.
  Pure resistors use an unexcited resistive voltage source. Supply R, L
  and C in ohms, henries and farads. Repeated series poles, active loads,
  overlapping constraints, local terminal coordinates and nonzero CST wire
  radii are unsupported.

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

The :download:`sphere history <../../testing/other_codes/cst/dgtd/sphere.txt>`
defines a PEC sphere of radius 12 mm with a 2.5 GHz farfield monitor.
After creating ``sphere.cst``, run

.. code-block:: console

   python -m gprMax.toolboxes.cst sphere.cst --output scattering.cst --duration-ns 4 --pml-mm 12 --max-size-mm 4 --curvature-points 44

The incident wave travels along +z with x polarisation. DGTD uses a
Ricker pulse centred in the requested band. Backscatter is at
:math:`\theta=180^\circ`. See :doc:`CST_validation` for the Mie check.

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
for a square feed or ``feed_radii={1: 0.0015}`` for a round feed. Set
``load_widths={1: 0.0008}`` or ``load_radii={1: 0.0004}`` to override the
first lumped element. ``build_scene`` prepares one transient and
``run_project`` orchestrates the sweep and publication.

The default is P2 on a coarse linear tetrahedral mesh with 20 mm UPML.
The default maximum size is one third of the exterior clearance.
``--precision native`` uses double precision. ``--precision mixed``
selects single-precision field storage with double-precision operators
and reductions. Use ``--order``, ``--max-size-mm`` and ``--pml-mm`` to study spatial error.
For curved boundaries, ``--curvature-points`` sets the target number of
mesh edges per circle while keeping the viewer geometry linear.

By default, DGTD checks the first layer of elements around volume feeds
and can try one finer mesh within a work budget. This preserves the
physical feed dimensions. Check ``feed_refinement`` in ``convergence.json``
or ``/dgtd/feed_refinement`` in ``simulation.h5`` for the decision and
reason. The trial applies to models without waveguide ports or separate
adaptation pilots. Use ``--fixed-feed-mesh`` or ``feed_refinement=False`` to
skip it when reproducing a fixed mesh study.

``--refinements 1`` or ``2`` requests local adaptation pilots. A proposal
can be rejected on cost or quality grounds. ``--compare-refinements``
repeats the accepted coarser levels for isolated port runs and records
changes at common valid frequencies in ``mesh_comparison.json``.

The default upper time limit uses twenty estimated pulse widths.
``--duration-ns`` overrides it. Automatic checks run every half-period
at the lower band edge. The default stopping test requires
residual energy below -40 dB and relative complex DFT change below 0.001
for three consecutive checks after excitation. Controls are ``--energy-db``,
``--dft-tolerance`` and ``--consecutive``. Use ``--no-convergence`` or
``energy_db=None`` for the full window. The saved CST transient controls
have no effect. Inspect ``convergence.json`` for each run. ``time_window``
means the stopping test remained unsatisfied. Near-zero channels can give
large relative changes. Check the absolute change in the quantity of interest
across time windows as well as meshes.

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

To recreate the WR90 comparison with a 0.001 absolute tolerance, use
the input project with its saved FEM results and the published project
from the first example. Run from the repository root.

.. code-block:: console

   python testing/other_codes/cst/dgtd/compare_networks.py guide.cst network.cst wr90.csv --limit 0.001

.. toctree::
   :maxdepth: 1

   CST_validation
