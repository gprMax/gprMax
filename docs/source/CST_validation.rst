CST comparisons and analytical checks
======================================

Use the :doc:`CST toolbox guide <inc_CST>` for input histories and run
commands. This page separates three questions. Does the exported CST file
preserve the computed data? How closely do the two discretisations agree?
Does either solver reproduce a known solution?

The references used second-order tetrahedral frequency-domain FEM in
CST Studio Suite 2024 SP5. The DGTD comparisons used native double precision
on CUDA with a separately generated linear tetrahedral mesh. P1 and P2
denote the field order. The independent cavity test below used CUDA
and quadratic geometry unless stated otherwise.
These examples cover selected geometries and excitations.

.. _cst-material-check:

Material import and time-domain checks
--------------------------------------

Download the :download:`multi-material antenna history
<../../testing/other_codes/cst/dgtd/materials.txt>`. Use the
:doc:`project creation example <inc_CST>` with ``materials.txt``
and save it as ``materials.cst``. The ten test blocks beside the
dipole include a diagonal medium with Debye, Lorentz and Drude
polarisation on its x, y and z axes. A separate resistive wall
definition exercises parsing without adding a wall to the mesh.
The material values are synthetic test inputs.

.. code-block:: console

   python -m gprMax.toolboxes.cst materials.cst --inspect
   python -m gprMax.toolboxes.cst materials.cst --output check.cst --points 5 --order 2 --max-size-mm 6 --pml-mm 12 --duration-ns 10

Use ``--gpu 0`` to run on the first CUDA device. Check
``check_dgtd/materials.json``. For ``diagonal`` the x relaxation time
is 40 ps, the y damping coefficient is :math:`10^9` s⁻¹ and the
z collision rate is :math:`2\times10^9` s⁻¹. For ``substrate`` the
target is :math:`4.3(1-j\,0.025)` across 2–3 GHz. The reported
maximum relative complex error was about 0.30% on 81 samples.
See :ref:`the material mapping <cst-materials>` for the error limits.

The P2 CUDA run used 38,027 physical tetrahedra. Three consecutive
checks passed at 5.501 ns. At the last check the relative energy was
:math:`3.14\times10^{-11}` and the relative DFT change was
:math:`1.15\times10^{-8}`. All five frequencies passed the incident
power and mesh resolution checks. CST's Python results reader returned
the same five complex :math:`S_{11}` values as the exported CSV.
This verifies data transfer and time convergence. A mesh convergence
study would require another mesh.

The automated checks run without CST from the repository root.

.. code-block:: console

   python -m pytest -q tests/toolboxes/test_cst_materials.py

They evaluate the imported constitutive laws against analytical responses,
including frequencies between table entries. A small 3D LTS-AB3 test
compares all final field components and three port voltage traces with
the same anisotropic material specified through the gprMax Python API.

A separate 2–3 GHz import check used the material definitions supplied
with CST Studio Suite 2024 SP5. Of 779 definitions, 745 passed. For 21
magnetic responses and seven electric responses the error exceeded a
fit limit. Five tables lacked band coverage and one bulk permeability
was below one. This check measures import coverage at that band.
It does not establish agreement with a CST field solution.

Networks and arrays
-------------------

Download the :download:`complex coefficients
<../../testing/other_codes/cst/dgtd/networks.csv>`. Each row compares one
channel at one common frequency without interpolation. The measure is
:math:`|S_{\rm DGTD}-S_{\rm CST}|`, including phase. A blank readback
column means that the comparison used the raw DGTD sample directly.

.. list-table:: Maximum absolute complex difference over five frequencies
   :header-rows: 1
   :widths: 42 14 16 28

   * - Model
     - Samples
     - Maximum
     - DGTD stopping
   * - WR90, P2, 6 ns
     - 20
     - 0.001154
     - Time limit
   * - WR90, P2, 7 ns
     - 20
     - 0.000791
     - Time limit
   * - Two ports with two modes each, P1
     - 80
     - 0.013071
     - 4 ns limit
   * - Array, independent sources, P1
     - 20
     - 0.06713
     - 5 ns limit
   * - Array, 90° relative phase, P1
     - 10
     - 0.08576
     - Converged
   * - Array, 90° relative phase, P2
     - 10
     - 0.07170
     - Converged

**Straight guide.** For the 8–11 GHz WR90 guide, the broadband launch
extends below cutoff. Preserving the isolated mode's electric-field
phase across cutoff corrected a reference rotation. The historical
5 ns result before the fix had a maximum difference of 0.079394.
Changing the corrected run from 6 to 7 ns changed a coefficient by up
to 0.001779. At 7 ns both channels met the energy test but the relative
DFT test remained unsatisfied. For source 1 alone a tighter 2.35 mm
mesh at 6 ns gave a maximum difference of 0.000903. More work is needed
to establish joint time and mesh convergence.

**Multimode guide.** A 39 mm wide bore, two ports and two modes per port
give four solves and sixteen curves over 8.8–10.8 GHz. Use ``--order 1
--pml-mm 5 --duration-ns 4 --points 5``. Check the mode maps, reference
directions and propagation status before comparing cross-mode terms.

**Array.** The two apertures are 36 mm apart. For incident voltages
proportional to :math:`(1,j)`, the FEM references were
:math:`S_{11}+jS_{12}` and :math:`S_{22}-jS_{21}`. Use the two
``--drive`` arguments in the guide with ``--pml-mm 7 --duration-ns 5
--angular-step 10 --points 5``. Superposing the isolated DGTD P1 columns
reproduced the coherent DGTD P1 run within 0.00192. The larger difference
from FEM remains unresolved.

**Readback.** CST's native reader recovered all 170 complex samples
checked in this archive exactly. The set includes 10 historical
discrete-port samples described below. The reader also recovered the
input impedance from a DGTD ideal-voltage run. That case has no CST
frequency-domain reference. Readback measures the export path only.

.. _cst-feed-study:

Comparing line, sheet and volume feeds
--------------------------------------

See :ref:`dgtd-line-validation` for the current finite-radius line
and its gprMax comparison with a fitted cylinder and a Yee volume feed. The earlier
studies below use either an unregularized line or a specified volume.
Use the explicit dimensions below when reproducing the square feeds.

The dipole has two PEC rods with 4 mm square cross sections. Their
ends are at :math:`z=\pm 2` mm and :math:`z=\pm 25` mm. A 50 Ω port
spans the 4 mm vacuum gap. The comparison uses 2–3 GHz, P2 fields, a
12 mm UPML and a 4 ns time limit.

**Historical line model.** At 2.5 GHz adaptive CST gave
:math:`0.3474+0.4435j` and the former two-point DGTD import gave
:math:`0.8629+0.0044j`. The largest complex discrepancies over five
frequencies were 1.1044 unloaded and 0.8188 with a separate 100 Ω
resistor. These are the ``dipoleFine`` and ``shuntFine`` rows in the
network archive. The old DGTD runs met their time stopping criteria.
The CST answer also changed with mesh adaptation. The discrepancy
alone cannot identify a violation of charge conservation.

**Volume model.** Replacing the current path changes the excitation.
A 4 mm square vacuum gap at the 6 mm maximum mesh size gave
:math:`0.1337-0.0875j`. Use the :ref:`volume-feed controls
<cst-volume-feeds>` to test a physical cross section. Agreement with a
zero-radius CST reference is an unsuitable way to tune the radius.

For a linear cylinder the mesher extrudes a regular inscribed polygon
so the axial source is tangent to every side facet. Its actual area is

.. math::

   A_n = \frac{n a^2}{2}\sin\left(\frac{2\pi}{n}\right).

At 16 sides this is 2.55% smaller than :math:`\pi a^2`. For a shape
comparison use a square of side :math:`\sqrt{A_n}`. The mesh regression
in ``tests/dgtd/test_dgtd_mesh.py`` checks both end currents, the absolute
side flux, the voltage of a uniform field and the voltage rate per ampere
for all three coordinate axes.

.. _cst-dipole-comparison:

Comparing CST, FDTD and DGTD on the same dipole
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The rods, gap, reference impedance and five frequencies are identical.
The ports apply different constraints on the fields. The closest match
of the *specified current distribution* is between the DGTD square
volume and the FDTD current volume. A CST face port has zero thickness,
and CST calculates its field over the face.

.. figure:: ../../images_shared/dipole_feed_comparison.png
   :width: 900px
   :align: center

   Reflection and reactance for the 50 mm dipole. Markers show the
   simulated values. The lines between them only guide the eye. The
   plot uses the tighter CST adaptation, 1/3 mm Yee spacing and a 3 mm
   DGTD maximum element size.

.. list-table:: Results at 2.5 GHz with 50 Ω reference impedance
   :header-rows: 1
   :widths: 38 26 13 23

   * - Model
     - Complex S11
     - S11 (dB)
     - Input impedance (Ω)
   * - CST discrete face port
     - 0.0462 − 0.0049j
     - −26.67
     - 54.84 − 0.53j
   * - FDTD current sheet
     - 0.1044 + 0.0217j
     - −19.44
     - 61.59 + 2.70j
   * - FDTD current volume
     - 0.1060 − 0.0453j
     - −18.77
     - 61.57 − 5.65j
   * - DGTD P2 square volume
     - 0.1111 − 0.0335j
     - −18.71
     - 62.34 − 4.23j
   * - FDTD transmission line
     - 0.1504 + 0.1891j
     - −12.34
     - 62.15 + 24.97j
   * - CST discrete edge port (target missed)
     - 0.4400 + 0.4701j
     - −3.82
     - 54.75 + 87.94j

**CST checks.** Both ports used second-order frequency-domain tetrahedra.
For the edge port, changing the adaptation target from 0.02 to 0.002
changed the final complex S11 by up to 0.18183. Four of the five
frequencies hit the ten-pass limit before reaching the tighter target.
At 2 GHz the last change was 0.03265. This line result is unsuitable
as an impedance reference for this comparison.

The 1.77123 mm wide face reached the tighter target at all five
frequencies. The maximum change between the two final face-port curves
was 0.00326. The tight face run finished with 15,545 tetrahedra.
The :download:`103 individual adaptation steps
<../../testing/other_codes/cst/dgtd/dipole_adaptation.csv>` record the
per-pass values. CST can recompute earlier frequencies on a later mesh,
so use the final exported curves for comparisons between solvers.

**Exterior clearance.** Refining the mesh within one domain tests a
different source of error from moving the open boundary. For the face
port the latter had the larger effect. These
:download:`additional CST solves <../../testing/other_codes/cst/dgtd/dipole_face_controls.csv>`
all met the 0.002 per-pass target at the five frequencies. The last
column gives the largest absolute complex S11 difference from the
1/3 mm FDTD sheet over those frequencies.

.. list-table::
   :header-rows: 1
   :widths: 33 17 29 21

   * - CST face clearance
     - Tetrahedra
     - Z at 2.5 GHz (Ω)
     - Max difference
   * - 29.979 mm
     - 15,545
     - 54.84 − 0.53j
     - 0.07091
   * - 29.979 mm, fine
     - 118,620
     - 54.86 − 0.73j
     - 0.07514
   * - 59.958 mm
     - 51,757
     - 62.47 + 2.64j
     - 0.01008
   * - 89.938 mm
     - 105,370
     - 61.74 + 2.62j
     - 0.00878

For the fine control, set ``Solid.SetMeshStepwidthTet`` to 1 mm on
both PEC arms and ``MeshAdaption3D.MinPasses`` to nine. CST limited
mesh growth at four frequencies. This change moved complex S11 by
up to 0.00639. For each larger domain, start from the original tight
face history and set all six ``Background`` spaces to 59.9584916 or
89.9377374 mm. These are independent CST controls. The DGTD importer
uses those larger uniform clearances directly and adds its own UPML.

The two increases in clearance changed complex S11 by up to 0.08099
and 0.01670 respectively. The new meshes also differ. The smaller
discrepancy with the sheet in the larger domains supports checking
clearance separately before attributing an error to the port. These
runs do not establish convergence across the band.

**FDTD controls.** The standard model uses a 50 Ω ``TransmissionLine``
across the 4 mm gap. The sheet and volume curves are two separate
validation experiments made with the :download:`FDTD dipole script
<../../testing/other_codes/cst/dgtd/dipole_fdtd.py>`. They use existing
``HertzianDipole`` current sources and ``Rx`` receivers on z-directed
Yee edges. The separate tagged-volume test below compares prescribed
current with the native FDTD transmission-line port.

For the sheet, distribute one pulse over a strip 1.77123 mm wide in
the plane :math:`y=0`. For the volume, distribute it over a square of
that width. Each transverse weight :math:`w_e` is the fraction of the
width or area overlapping the edge's dual cell. At every z step the
weights sum to one. Assign :math:`I_e=w_e I` and use the same weights
to measure voltage. For harmonic current and field samples,

.. math::

   V = -\Delta z \sum_{e} w_e E_{z,e},\qquad
   Z_{\rm in} = V/I,\qquad S_{11}=\frac{Z_{\rm in}-50}{Z_{\rm in}+50}.

Use each signal's physical time origin in the DFT. The impressed
current is offset by half a time step from the electric field.
The distributed runs recorded 6 ns. Truncating the finest runs to
4 ns changed complex S11 by less than :math:`3\times10^{-8}`.
For the built-in line use :math:`(V_{\rm total}-V_{\rm inc})/V_{\rm inc}`
from the 4 ns run. The Yee model rounds the 29.979 mm free-space
clearance to 30 mm and uses a 12 mm PML.

**Mesh sensitivity.** Each entry is the largest absolute complex S11
change over the five bins. The FDTD columns compare 1, 0.5 and 1/3 mm
spacing. DGTD uses maximum element sizes of 6, 4 and 3 mm, each with
the same 1.771228 mm square and local sizing enabled.

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Model
     - Coarse to medium
     - Medium to fine
   * - FDTD transmission line
     - 0.06770
     - 0.04656
   * - FDTD sheet
     - 0.01760
     - 0.00461
   * - FDTD volume
     - 0.01487
     - 0.00438
   * - DGTD P2 volume
     - 0.02045
     - 0.01151

At the finest settings the two volume models differed by at most
0.01281. At 29.979 mm clearance the tight CST face differed from the
FDTD sheet by up to
0.07091 and from the DGTD volume by up to 0.07122. A stable face-port
result does not demonstrate equality to a prescribed uniform sheet or
volume source. The measured differences do not establish the accuracy
of the chosen width for a particular physical connector.

**Reproduction.** The :download:`comparison CSV
<../../testing/other_codes/cst/dgtd/dipole_comparison.csv>` contains
the complex response and impedance at each frequency. In CST run the
:download:`edge <../../testing/other_codes/cst/dgtd/dipole.txt>` and
:download:`face <../../testing/other_codes/cst/dgtd/dipole_face.txt>`
histories. Apply the final ``MeshAdaption3D`` block from the face
history to either model for the tight run, and omit it for the default.
Use the edge project with an explicit DGTD square width. Use separate
output names when repeating the commands at different mesh sizes.

.. code-block:: console

   python -m gprMax.toolboxes.cst dipole.cst --output square3.cst --feed-width-mm 1 1.7712276555 --max-size-mm 3 --pml-mm 12 --points 5 --duration-ns 4 --order 2 --gpu 0
   python -m testing.other_codes.cst.dgtd.dipole_fdtd line --step-mm 0.3333333333333333 --gpu 0
   python -m testing.other_codes.cst.dgtd.dipole_fdtd sheet --sheet --step-mm 0.3333333333333333 --gpu 0
   python -m testing.other_codes.cst.dgtd.dipole_fdtd volume --volume --step-mm 0.3333333333333333 --gpu 0
   python docs/plots/dipole_comparison.py

Extruding a CST face in DGTD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use the original tight face history to isolate thickness effects.
Keep the 1.77123 mm width along x, the 4 mm gap along z, and the
50 Ω reference. The archived volume extends 0.44281 mm in total
along y. To halve its thickness, specify 0.22140 mm. Each example
below keeps the original sheet in the CST project. The DGTD run
directory records the actual volume in ``volume_feeds.json``.

.. code-block:: console

   python -m gprMax.toolboxes.cst dipoleFace.cst --output face4.cst --max-size-mm 4 --pml-mm 12 --points 5 --duration-ns 4 --order 2 --gpu 0 --face-thickness-mm 1 0.442806913875
   python -m gprMax.toolboxes.cst dipoleFace.cst --output face3.cst --max-size-mm 3 --pml-mm 12 --points 5 --duration-ns 4 --order 2 --gpu 0 --face-thickness-mm 1 0.442806913875
   python -m gprMax.toolboxes.cst dipoleFace.cst --output thin4.cst --max-size-mm 4 --pml-mm 12 --points 5 --duration-ns 4 --order 2 --gpu 0 --face-thickness-mm 1 0.2214034569375

Compare the first two runs to estimate mesh sensitivity at fixed
thickness. Use the first and third for thickness sensitivity at fixed
maximum element size. The local tetrahedra and time steps can change
when the geometry changes. Neither comparison alone establishes
equivalence to a zero-thickness sheet.

The :download:`extrusion results <../../testing/other_codes/cst/dgtd/dipole_extrusion.csv>`
are from P2 LTS-AB3 runs. All three met their time stopping criteria
near 3.25 ns. CST's reader recovered all 15 complex samples exactly.
The last column compares with the CST sheet at 89.938 mm clearance,
using the maximum absolute complex S11 difference over the five bins.
The DGTD domain retains the 29.979 mm clearance of the input project.

.. list-table::
   :header-rows: 1
   :widths: 18 18 16 29 19

   * - Thickness
     - Max size
     - Tetrahedra
     - Z at 2.5 GHz (Ω)
     - Max difference
   * - 0.443 mm
     - 4 mm
     - 70,641
     - 63.25 + 2.91j
     - 0.02042
   * - 0.443 mm
     - 3 mm
     - 160,870
     - 62.36 + 1.69j
     - 0.01573
   * - 0.221 mm
     - 4 mm
     - 70,467
     - 62.96 + 3.92j
     - 0.01829

At the default thickness, reducing the mesh limit changed complex S11
by up to 0.01272. Halving the thickness at the 4 mm limit changed it
by up to 0.00948. The default is a modelling estimate. The mesh
sensitivity here is large enough to preclude choosing an optimum
thickness from these three runs.

Voxelised FDTD feed shapes
^^^^^^^^^^^^^^^^^^^^^^^^^^

The square volume in the plot uses fractional dual-cell overlaps. A
separate experiment measures the effect of using *whole* tagged cells.
It adds a free-space box or cylinder with ``tag="feed_gap"`` between
the rods and reads the final cell labels from a geometry-only run.
The :download:`voxel experiment <../../testing/validation/voxel_feed.py>`
accepts a connected cross section extruded along x, y or z. A taper
would need additional current components to preserve continuity.

For :math:`N` tagged cells per cross section, each cell contributes
:math:`1/(4N)` of the total current to each of its four parallel Yee
edges. Sum the contributions on shared edges. The resulting current
is the same at every cut. Its discrete divergence vanishes at all
interior nodes. Use these same weights to measure voltage so that
terminal power equals the sum of the powers at the edges.

Both shapes request an area of 3.13725 mm². The
:download:`voxelised results <../../testing/other_codes/cst/dgtd/dipole_voxels.csv>`
show how that area changes with the grid. Both shapes cover the same
four cells at 1 mm spacing. At 0.5 mm the box covers 16 cells and
the cylinder covers 12. Their reactances at 2.5 GHz are then
−7.31 Ω and −5.67 Ω. At 1/3 mm the areas are 4.00 and 3.56 mm²,
giving −7.43 Ω and −6.57 Ω. Check the realised area when comparing grids.

The ``--voxel`` checks prescribe current using Hertzian dipoles.
They have no transmission-line or network feedback. To repeat the
checks, use the commands below and repeat the two dipole runs at
1 mm and 1/3 mm spacing.

.. code-block:: console

   python -m testing.validation.voxel_feed
   python -m testing.other_codes.cst.dgtd.dipole_fdtd box05 --voxel box --step-mm 0.5 --gpu 0
   python -m testing.other_codes.cst.dgtd.dipole_fdtd cylinder05 --voxel cylinder --step-mm 0.5 --gpu 0

**Native matched line.** To connect a 50 Ω source to the same voxel
sets, use :ref:`gap and polarisation <fdtd-volume-terminal>`.
The :download:`matched-line results <../../testing/other_codes/cst/dgtd/dipole_native_fdtd.csv>`
use 4 ns, double precision, CPU at 1 mm and CUDA at the two finer
spacings. The maximum absolute complex S11 differences from the
prescribed-current controls over both shapes and five frequencies
were 0.0000675, 0.0000171 and 0.00000763 at 1, 0.5 and 1/3 mm
respectively. This checks the coupling and time sampling for a
given voxelisation. It does not bound the error in the feed area.

.. code-block:: console

   python -m testing.other_codes.cst.dgtd.dipole_fdtd linebox05 --gap box --step-mm 0.5 --gpu 0
   python -m testing.other_codes.cst.dgtd.dipole_fdtd linecyl05 --gap cylinder --step-mm 0.5 --gpu 0

Size, shape and time stepping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run the :download:`dipole history <../../testing/other_codes/cst/dgtd/dipole.txt>`
with the following settings. Use a fresh output name for each mesh and
repeat with maximum sizes of 4 and 3 mm. Set the same size in both runs.
The manual size, shape and field-order comparisons use fixed mesh controls.
``--fixed-feed-mesh`` disables the automatic local trial. Each change of
geometry or maximum size still generates a new mesh.

.. code-block:: console

   python -m gprMax.toolboxes.cst dipole.cst --output round.cst --feed-cylinder-radius-mm 1 1.5 --fixed-feed-mesh --max-size-mm 6 --pml-mm 12 --duration-ns 4 --points 5 --gpu 0
   python -m gprMax.toolboxes.cst dipole.cst --output square.cst --feed-width-mm 1 2.624557445088908 --fixed-feed-mesh --max-size-mm 6 --pml-mm 12 --duration-ns 4 --points 5 --gpu 0

The :download:`dipole results <../../testing/other_codes/cst/dgtd/feeds.csv>`
give complex S11, actual area, fine and coarse time steps, stride counts,
field orders and time in the solver loop. Timings on shared TITAN RTX
devices illustrate cost and can vary with other work on the server.
The P2 sweeps passed the transient stopping checks near 3.25 ns.
The tables compare maximum absolute **complex** S11 differences over
five equally spaced frequencies from 2 to 3 GHz.

.. list-table:: Equal-area square versus 16-sided cylinder
   :header-rows: 1
   :widths: 19 20 20 20 21

   * - Area (mm²)
     - Size (mm)
     - Cylinder step (fs)
     - Square step (fs)
     - S11 change
   * - 3.057
     - 6
     - 5.67
     - 28.55
     - 0.000995
   * - 3.057
     - 4
     - 5.17
     - 30.53
     - 0.001440
   * - 3.057
     - 3
     - 12.27
     - 21.42
     - 0.002554
   * - 6.888
     - 6
     - 15.19
     - 26.21
     - 0.002134
   * - 6.888
     - 4
     - 15.19
     - 28.43
     - 0.002146
   * - 6.888
     - 3
     - 17.44
     - 16.89
     - 0.002556

The smaller pair used a 0.999308 mm radius and a 1.748495 mm square
side. The larger pair used 1.5 mm and 2.624557 mm. Each shape was
remeshed separately. On this dipole, the small square allowed a much
longer fine step. The advantage varied with the tetrahedra and disappeared
for the larger area on the finest mesh.

* Changing the radius from 0.999308 to 1.5 mm changed S11 by 0.0442,
  0.0447 and 0.0451 at the three mesh sizes. Increasing it from 1.5 to
  1.75 mm changed S11 by 0.0166 on the 6 mm mesh.
* Keeping the same feed and changing the mesh size from 6 to 4 mm
  changed S11 by 0.0219–0.0223. From 4 to 3 mm the changes were
  0.0115–0.0128. The study shows sensitivity to both area and mesh.
  Further mesh refinement is needed to resolve small shape differences.
* Increasing the side count from 16 to 24 at 1.5 mm radius on the
  6 mm mesh changed S11 by 0.00222 and the fine step from 15.19 to
  6.54 fs. The inscribed area also changed.
* Matching the **nominal circle** instead gives a 1.771228 mm square
  side and 3.137 mm² area at the smaller radius. Its S11 differed from
  the 16-sided cylinder by 0.00261 and 0.00271 on the 6 and 4 mm meshes.
  The fine steps were 32.56 and 32.61 fs.

The native CST reader recovered all 65 complex samples from the 13
volume sweeps exported to CST. These are additional to the 170 samples
above. A matched finite-area FEM reference is still needed for these feeds.

Automatic sizing around a square feed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :download:`automatic feed results <../../testing/other_codes/cst/dgtd/automatic_feeds.csv>`
give complex S11 at five frequencies and the mesh decision for each run.
All three used P1, four-level LTS-AB3 and a fixed 3.25 ns window.
Reproduce the unloaded dipole with the same history and Gmsh 4.15.2.

.. code-block:: console

   python -m gprMax.toolboxes.cst dipole.cst --output automatic.cst --feed-width-mm 1 1.7712276555 --order 1 --max-size-mm 4 --pml-mm 12 --duration-ns 3.25 --no-convergence --points 5 --gpu 0

The trial measures the largest outward reach of the first layer of
tetrahedra beside the feed in units of the equal-area radius. The
:ref:`radial estimate <dgtd-feed-resolution>` gives a P1 target of 0.328.
The work ratio estimates candidate updates per simulated second relative
to the original mesh. Only the selected mesh was time stepped.

.. list-table:: Automatic sizing decisions
   :header-rows: 1
   :widths: 30 23 14 14 19

   * - DGTD input
     - Reach before → trial
     - Work ratio
     - Trial
     - Tetrahedra used
   * - Toolbox dipole
     - 2.973 → 1.858
     - 0.895
     - Accepted
     - 69,388
   * - Toolbox dipole with shunt
     - 2.932 → 2.860
     - 1.301
     - Declined
     - 69,602
   * - Native dipole
     - 2.771 → 1.816
     - 0.890
     - Accepted
     - 69,671

For the shunt, add a 100 Ω resistor across the gap at x = 1 mm and
y = 0. Set ``--feed-width-mm 1 1 --load-width-mm 1 1`` for the
two adjacent 1 mm squares. The worst reach
decreased by only 2.43%, below the required 5%, so DGTD retained the
original mesh.

The unloaded toolbox run used the named volume ``cst_gap_1``. The
archived native run used the former automatic square between the
same endpoints. Both generated a 1.771228 mm square of area
3.137247 mm² on different meshes. For that geometry today add a
tagged ``Box`` and specify ``gap`` and ``polarisation="z"``. Their maximum complex S11 difference was 0.00207. Neither trial
reached the radial target. These DGTD runs test mesh selection and have
no matched FEM reference.

Testing the first exterior layer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use the :download:`order comparison <../../testing/other_codes/cst/dgtd/feed_orders.py>`
on a saved P2 mesh. Repeat with ``--layers 1`` and a new output directory.
For the 3.057 mm² square add ``--shape square`` and supply the matching
mesh file. For 3.137 mm² use ``--shape nominal``. Set ``--max-size-mm``
to match the reference run.

.. code-block:: console

   python -m testing.other_codes.cst.dgtd.feed_orders dipole.cst round_dgtd/simulation.h5 control --layers 0 --gpu 0
   python -m testing.other_codes.cst.dgtd.feed_orders dipole.cst round_dgtd/simulation.h5 layer --layers 1 --gpu 0

Both runs use four-level LTS-AB3 for 3.25 ns. The control uses the
higher degree on protected cells, including the gap and UPML. The
second run promotes **only** the additional tetrahedra sharing a side
face with the gap. The driver verifies identical coordinates, connectivity
and order assignments. ``--layers -1`` gives a uniform baseline.

For a P2 background with a P3 ceiling on the 6 mm mesh, the 1.5 mm
cylinder had 16,296 protected cells out of 22,218. Adding the 32 side
neighbours changed S11 by at most 0.0000040. The fine step remained
9.30 fs and the time loop went from 233 to 238 s. For the smaller
equal-area square, promoting 16 neighbours changed S11 by 0.0000113.
The fine step fell from 26.18 to 22.62 fs and the loop went from 139
to 147 s. Raising the ceiling itself changed many more cells.

With ``--base-order 1``, the 6 mm background passed the mesh-frequency
check only at 2 GHz. The CSV leaves invalid bins blank. At 2 GHz the
P1 to P2 exterior change was 0.000047 for the 1.5 mm cylinder and
0.000119 for the 3.137 mm² square. Local promotion left the limiting
background resolution unchanged.

On the **4 mm mesh**, the 3.137 mm² square passed the mesh check at
all five frequencies. Use ``--shape nominal --base-order 1 --max-size-mm 4``
with a P2 reference generated using ``--fixed-feed-mesh --feed-width-mm 1 1.7712276555151003``.
Of 69,259 tetrahedra, 47,568 were protected at P2, including 24 in the
gap. Promoting the 16 side neighbours changed complex S11 by at most
**0.0000804**. The fine step decreased from 37.49 to 32.61 fs. With
all cells at P1 the step was 55.39 fs. The difference between uniform
P1 and uniform P2 reached 0.0658. Uniform P2 is a comparison on the
same mesh and ran to its stopping check at 3.253 ns. The other three
runs ended at 3.250 ns.

For this antenna, retaining a P1 background and promoting the first
layer recovered very little of the difference between uniform orders.

**Local mesh sizes on the same antenna.** Use the :download:`dipole
sizing experiment <../../testing/other_codes/cst/dgtd/feed_sizing.py>`
with the unmodified P1 output (``--layers -1``) above. The test
supplies 40 fixed targets at the original gap and side-cell centres
through the internal mesh reader. Repeat with 0.9 mm and a fresh output
directory, using the same original P1 solution for both runs.

.. code-block:: console

   python -m testing.other_codes.cst.dgtd.feed_sizing dipole.cst p1/simulation.h5 local12 --target-mm 1.2 --gpu 0

The 1.2 and 0.9 mm targets increased the number of feed tetrahedra
from 24 to 190 and 208. The fine step fell from 55.39 fs to 25.51
and 25.92 fs. All five bins passed the mesh check. S11 changed by up
to 0.01380 and 0.01869 from the P1 baseline. The two remeshed runs
differed by up to 0.00531. The actual median edge inside the feed
changed only from 0.850 to 0.839 mm between those runs. Gmsh also
regenerated the surrounding mesh. These changes measure sensitivity.
Use the following cavity comparison to see the errors against a known
solution.

.. _cst-cavity:

Independent cylindrical cavity solution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run the :download:`analytical test
<../../testing/validation/cylindrical_feed.py>` from the repository root.

.. code-block:: console

   python -m testing.validation.cylindrical_feed --csv cavity.csv

A uniform axial current fills a cylinder of radius 4 mm between the
caps of a vacuum PEC cavity of radius 12 mm and height 4 mm. A 50 Ω
transmission line excites the gap. For a unit transformed current,
:math:`J_z=1/(\pi a^2)` inside the feed and zero outside. With
:math:`s=27\times 10^9\,{\rm s}^{-1}+j2\pi f` the independent radial
solution satisfies

.. math::

   \frac{1}{r}\frac{d}{dr}\left(r\frac{dE_z}{dr}\right)
   -\frac{s^2}{c_0^2}E_z = s\mu_0J_z,\qquad
   H_\phi = \frac{1}{s\mu_0}\frac{dE_z}{dr}.

The solution is finite at the axis, has continuous :math:`E_z,H_\phi`
at the feed radius and satisfies :math:`E_z=0` at the outer wall. The
test matches modified Bessel functions at the interface and computes
impedance from the area average. It transforms the measured fields,
voltage and current using the same exponential weight. This suppresses
a finite-window tail in the cavity. These are **complex-frequency**
checks, distinct from real-frequency antenna S-parameters.

With P2 fields, 487 tetrahedra, a 3.5 mm target size and a 0.8 ns LTS-AB3
run, the checks use 3, 7 and 11 GHz and probes at 2, 7 and 10 mm from the
axis. The table shows the worst complex errors from the
:download:`cavity measurements <../../testing/validation/cylindrical_feed.csv>`.

.. list-table::
   :header-rows: 1
   :widths: 24 17 19 19 21

   * - Geometry
     - Z
     - E/I
     - H/I
     - Absolute S11
   * - Linear
     - 3.634%
     - 2.931%
     - 8.042%
     - 0.01767
   * - Quadratic
     - 0.01692%
     - 0.08209%
     - 0.16584%
     - 0.00008373

The quadratic run passed all 24 checks. With ``--geometry-order 1``
the same coarse imported CAD mesh missed 22 checks. Both the cavity wall
and the source are curved in the exact problem. This experiment tests
the gap operator and the sensitivity to geometry order. It does not
establish the accuracy of a specific imported antenna.

To isolate the exterior field, run the :download:`layer test
<../../testing/validation/feed_layer.py>`. It places a probe at the
mapped reference barycentre of each of the 34 tetrahedra sharing a
cylindrical side face. The probe radii range from 4.559 to 4.634 mm.
At each frequency it compares all three magnetic components per ampere
with the analytical azimuthal field. The error is the Euclidean norm of
the differences divided by the norm of the reference over all 34 probes.
The table reports the largest ratio over the three frequencies.
See the :download:`probe results <../../testing/validation/feed_layer.csv>`.

.. code-block:: console

   python -m testing.validation.feed_layer --csv probes.csv --gpu 0
   python -m testing.validation.cylindrical_feed --order 1 --promote gap --csv gap.csv --gpu 0
   python -m testing.validation.cylindrical_feed --order 1 --promote layer --csv layer.csv --gpu 0

.. list-table:: Curved cavity with the same mesh in every run
   :header-rows: 1
   :widths: 15 14 15 16 20 20

   * - Bulk
     - Gap
     - Layer
     - Step (fs)
     - Layer H/I
     - Absolute S11
   * - P1
     - P1
     - P1
     - 121.51
     - 1.874%
     - 0.000650
   * - P1
     - P2
     - P1
     - 72.57
     - 1.873%
     - 0.000821
   * - P1
     - P2
     - P2
     - 68.87
     - 2.263%
     - 0.000810
   * - P2
     - P2
     - P2
     - 68.87
     - 0.302%
     - 0.0000837
   * - P2
     - P3
     - P2
     - 43.07
     - 0.296%
     - 0.0000858
   * - P2
     - P3
     - P3
     - 38.45
     - 0.274%
     - 0.0000848

In this cavity the P1 background dominates the error. Raising the first
exterior layer to P2 slightly improved S11 with the gap at P2, while
the measured field error increased. Uniform P2 gave much smaller errors
at the same fine step as the mixed P1/P2 layer run. The three P1 cases
passed 3, 9 and 8 of the 24 original checks respectively. The validation
script exits with an error for these cases and saves the comparisons.
The best-fit errors in :ref:`dgtd-feed-resolution` measure what a local
polynomial can represent. They omit propagation, interelement fluxes
and errors in the surrounding field.

Refining the mesh around a fixed feed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a fixed order, refine a neighbourhood around the **physical**
feed. Keep its radius and the source waveform unchanged. The local
cavity study sets a smaller target size through :math:`r=5` mm,
then increases it linearly to 3.5 mm at :math:`r=9` mm. This refines
both sides of the rim. A uniform control applies the same target to
the whole cavity. Gmsh generates a fresh quadratic mesh each time.
These are target sizes, distinct from the radial spans of individual
elements. Remeshing can also move cells outside the target region.

Keep the 34 original probes at the same physical positions. To avoid
favouring the original element centres, add 48 equally spaced probes
on each of three circles with radii 4.2, 4.6 and 5.2 mm in the midplane.
The plot shows the worst relative magnetic vector norm over the three
frequencies on these 144 probes, the worst absolute complex S11 error,
and the work implied by the actual time strides.

.. figure:: ../../images_shared/dgtd_feed_sizing.png
   :width: 860px
   :align: center

   Decreasing mesh targets from left to right. The local curves start
   at the original uniform mesh. Each cell update contributes one count
   regardless of degree. A P2 update costs more than a P1 update.

.. list-table:: Selected results with four-level LTS-AB3
   :header-rows: 1
   :widths: 23 12 13 15 19 18

   * - Mesh
     - Cells
     - Step (fs)
     - Ring H/I
     - Absolute S11
     - Updates/ns (millions)
   * - P1, 3.5 mm
     - 487
     - 121.51
     - 5.702%
     - 0.000650
     - 4.01
   * - P1, local 1.75 mm
     - 1,005
     - 40.90
     - 2.691%
     - 0.000366
     - 14.46
   * - P1, local 0.8 mm
     - 4,602
     - 19.37
     - 0.726%
     - 0.000499
     - 161.78
   * - P1, uniform 1.25 mm
     - 5,630
     - 31.47
     - 1.752%
     - 0.0000387
     - 106.70
   * - P2, 3.5 mm
     - 487
     - 68.87
     - 0.641%
     - 0.0000837
     - 7.01
   * - P2, local 1.75 mm
     - 1,005
     - 22.77
     - 0.377%
     - 0.0000130
     - 25.41

At P1 the 1.75 mm local target needed 14.46 million updates/ns,
compared with 31.20 million for a uniform 1.75 mm target. Ring errors
were 2.69% and 2.55% respectively. The uniform mesh reduced the S11
error to 0.000121. Further local refinement improved the field but
did not improve S11. In contrast, S11 improved at every step in the
P2 local sweep. These results concern this cavity. Small changes of
mesh size can produce a different tessellation and nonmonotone errors.

Use the :download:`complete sizing results
<../../testing/validation/feed_sizing.csv>` to see the two probe sets,
the fine step and the largest stride actually used. At the 0.8 mm
target 2,111 of the 4,602 elements were in the P1 feed. All of these
advanced on the fine clock. Even with stride eight available, the
number of cell updates reached about 40 times the P1 baseline.

To reproduce the 18 cases, repeat the command below with
``--sizing-study uniform``, ``local``, ``finer``, ``p2`` and ``mixed``,
using a separate filename each time. The last group repeats the mixed
P1/P2 comparison with the additional ring probes.

.. code-block:: console

   python -m testing.validation.feed_layer --sizing-study local --csv local.csv --gpu 0

Related methods
^^^^^^^^^^^^^^^

* In DGTD, `Li and Jiang (2013) <https://doi.org/10.1109/TMTT.2013.2261085>`_
  couple a finite rectangular current sheet through the jump in tangential
  magnetic field in the numerical flux. They use a line integral for the
  voltage. A line measurement can therefore coexist with a distributed
  source.
* Nédélec edge elements represent tangential field moments. A discrete
  voltage drop along an edge has a clear meaning in the finite-dimensional
  space. See `lumped circuits with Whitney elements
  <https://iris.uniroma1.it/handle/11573/45366>`_. That representation
  alone does not fix a physical conductor radius.
* In tetrahedral edge-element FEM, `Wang, Ji and Hubing (2002)
  <https://doi.org/10.1109/TEMC.2002.804776>`_ compare a filament, a
  coaxial aperture and an equivalent-radius strip for feeds and vias.
  Resolving the conductor radius matters when the feed inductance affects
  the input impedance. Even on the same fine mesh their strip improved
  on a one-edge probe. Their strip represents a conductor. The area match
  above compares two uniform impressed current volumes.
* For a physical thin wire, `Edelvik et al. (2003)
  <https://doi.org/10.1109/TAP.2003.814750>`_ couple a wire equation
  to a time-domain edge-element solver. `Li et al. (2016)
  <https://doi.org/10.1109/TAP.2016.2543803>`_ use a related
  field–wire–circuit formulation in DGTD. These models resolve wire
  dynamics that a simple gap does not include.

Scattering and native plots
---------------------------

The :download:`RCS data <../../testing/other_codes/cst/dgtd/rcs.csv>`
cover a linearly polarised wave travelling along +z with E along x.
The 2.5 GHz cut has :math:`\phi=0` and :math:`\theta=0,30,\ldots,180`
degrees. Cross sections are in square metres. Backscatter is the last
sample. All these DGTD transients passed their stopping checks.

* **PEC cube, 24 mm side.** The P2 backscatter difference from adaptive
  CST fell from 6.40% to 5.61% and 4.52% on the base, 6 mm and 4 mm
  meshes. At 4 mm the largest absolute difference was 5.03% of the peak
  CST value. The largest pointwise relative difference was 30.6% near
  the 60° minimum.
* **PEC cylinder, axis y, 24 mm diameter and length.** The 4 mm P2
  backscatter differed by 2.42% from CST.
* **PEC sphere, 12 mm radius.** At 4 mm the two solvers agreed within
  0.16% in backscatter. Both were more than 6% below the Mie solution.
  Increasing the DGTD target to 44 edges per circle reduced the DGTD
  backscatter error against Mie from 6.34% to 1.30%. The largest relative
  error over the seven angles was 1.97%. The refined DGTD backscatter
  differed from the original FEM reference by 5.55%. The analytical
  column uses ``examples.rcs.mie_pec.pec_sphere_bistatic_rcs`` with
  parallel polarisation.

CST's farfield viewer recomputed the P1 array directivity and 4 mm cube
RCS from the exported surfaces. At the seven angles the largest relative
changes from the corresponding DGTD HDF5 values were 0.090% and 0.107%.
